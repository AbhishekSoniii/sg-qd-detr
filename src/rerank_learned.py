"""Learned re-ranker (training-free for the moment-retrieval models themselves).

Every candidate (decoder guesses fused over the ensemble + saliency/CLAP segments, from postproc2.candidates) gets
a feature vector; a small gradient-boosted model learns to predict the candidate's IoU with the truth.
Trained on VALIDATION candidates only; 5-fold cross-validation grouped by question decides whether it beats the
hand-tuned linear score and which regularisation to use. Test is scored once with the chosen model.

Usage: .venv/bin/python src/rerank_learned.py [ensemble_name]     (default: mix)
"""
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(__file__))
import postproc as P  # noqa: E402
import postproc2 as P2  # noqa: E402
from metrics import iou_cross  # noqa: E402

OUT = "results/postproc"
# ===== LEARNED RE-RANKER (tested, not used in the final system): 14 numbers describing each candidate =====
FEATS = ["det", "is_cut", "sal_mass", "clap_mass", "sal_peak", "sal_mean_in", "clap_peak", "edge_contrast",
         "log_len_frac", "center", "agree", "det_rank", "sal_rank", "n_cands"]


# ===== compute those 14 features for every candidate of one question =====
def features(rows, z, sal_z, raws_q):
    L = len(sal_z)
    z = z[:L]
    # agreement: fraction of member models with a top-5 guess overlapping the candidate (IoU >= 0.5)
    tops = [sorted(zip(o["spans"].tolist(), o["prob"].tolist()), key=lambda x: -x[1])[:5] for o in raws_q]
    X = []
    for s, e, d, cut in rows:
        i, j = int(max(0, min(L - 1, np.floor(s)))), int(max(1, min(L, np.ceil(e))))
        j = max(j, i + 1)
        ins_s, ins_z = sal_z[i:j], z[i:j]
        out_edge = np.concatenate([sal_z[max(0, i - 2):i], sal_z[j:j + 2]])
        agree = np.mean([any(P2.iou1((s, e), sp) >= 0.5 for sp, _ in t) for t in tops])
        X.append([d, cut, P.mass(sal_z, s, e), P.mass(z, s, e), ins_s.max(), ins_s.mean(), ins_z.max(),
                  ins_s.mean() - (out_edge.mean() if len(out_edge) else 0), np.log((e - s + 1) / L), (s + e) / 2 / L,
                  agree, 0, 0, len(rows)])
    X = np.array(X, dtype=np.float32)
    X[:, FEATS.index("det_rank")] = (-X[:, 0]).argsort().argsort()
    X[:, FEATS.index("sal_rank")] = (-X[:, 2]).argsort().argsort()
    return X


# ===== features + overlap-with-truth labels for every question of a split =====
def build(name, split, thr):
    members = P2.members(name)
    raws = [pickle.load(open(f"{OUT}/raw_{v}_s{s}_{split}.pkl", "rb")) for v, s in members]
    gt = P.GT[split]
    data = {}
    for q in raws[0]:
        outs = [r[q] for r in raws]
        z = P.zsim(split, q)
        rows, sal_p, sal_z = P2.candidates(outs, z, thr)
        X = features(rows, z, sal_z, outs)
        y = iou_cross(np.array([[r[0], r[1]] for r in rows]), gt[q]).max(1)
        data[q] = (rows, X, y)
    return data


# ===== turn re-ranker scores into ranked answers (remove near-duplicates) =====
def to_preds(data, scores, nms, topk=10):
    preds = {}
    for q, (rows, X, y) in data.items():
        sc = scores[q]
        order = np.argsort(-sc)
        keep = []
        for k in order:
            r = rows[k]
            if all(P2.iou1(r, kk) <= nms for kk in keep):
                keep.append([r[0], r[1], float(sc[k])])
            if len(keep) == topk:
                break
        preds[q] = [[float(np.round(s)), float(np.round(e)), c] for s, e, c in keep]
    return preds


# ===== train the gradient-boosted trees to predict each candidate's overlap with the truth =====
def fit(data, qs, params):
    X = np.concatenate([data[q][1] for q in qs])
    y = np.concatenate([data[q][2] for q in qs])
    w = np.concatenate([np.full(len(data[q][2]), 1.0 / len(data[q][2])) for q in qs])  # each question counts once
    m = HistGradientBoostingRegressor(loss="squared_error", random_state=0, **params)
    m.fit(X, y, sample_weight=w)
    return m


# ===== MAIN: 5-fold cross-validation on validation, final fit, score test and real audio =====
def main(name="mix"):
    S2 = json.load(open(f"{OUT}/summary2.json"))[name]
    thr, nms = S2["thr"], S2["nms"]
    data = {sp: build(name, sp, thr) for sp in ("val", "test", "real")}
    qs = np.array(sorted(data["val"]))
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(qs), 5)
    grid = [dict(max_depth=d, max_iter=it, learning_rate=lr, min_samples_leaf=leaf, l2_regularization=1.0)
            for d in (2, 3) for it in (100, 200) for lr in (0.05,) for leaf in (40, 100)]
    linear = lambda d_: {q: np.array([r[2] + S2["a"] * x[3] + S2["b"] * x[2] + S2["c"] * r[3] for r, x in zip(*d_[q][:2])])
                         for q in d_}
    # cross-validated comparison on val (each fold's questions scored by a model trained on the other folds)
    def cv(params):
        sc = {}
        for f in folds:
            tr = [q for q in qs if q not in set(f)]
            m = fit(data["val"], tr, params)
            for q in f:
                sc[q] = m.predict(data["val"][q][1])
        return P.score(to_preds({q: data["val"][q] for q in qs}, sc, nms), "val")
    base_cv = P.score(to_preds(data["val"], linear(data["val"]), nms), "val")
    key = lambda m: m["mAP"] + m["R1@0.7"] / 4
    results = [(key(r), p, r) for p in grid for r in [cv(p)]]
    best_key, best_p, best_cv = max(results, key=lambda x: x[0])
    print("val linear (tuned on all val):", {k: round(base_cv[k], 2) for k in ("R1@0.5", "R1@0.7", "mAP")})
    print("val learned (5-fold CV)      :", {k: round(best_cv[k], 2) for k in ("R1@0.5", "R1@0.7", "mAP")}, best_p)
    m = fit(data["val"], list(qs), best_p)
    res = dict(params=best_p, val_cv=best_cv, val_linear=base_cv, features=FEATS)
    for sp in ("test", "real"):
        preds = to_preds(data[sp], {q: m.predict(data[sp][q][1]) for q in data[sp]}, nms)
        res[sp] = P.score(preds, sp)
        res[sp + "_linear"] = P.score(to_preds(data[sp], linear(data[sp]), nms), sp)
        json.dump(preds, open(f"{OUT}/preds_{name}_learned_{sp}.json", "w"))
        print(sp, "linear", {k: round(res[sp + "_linear"][k], 2) for k in ("R1@0.5", "R1@0.7", "mAP")},
              "-> learned", {k: round(res[sp][k], 2) for k in ("R1@0.5", "R1@0.7", "mAP")}, flush=True)
    pickle.dump(m, open(f"{OUT}/reranker_{name}.pkl", "wb"))
    allr = json.load(open(f"{OUT}/summary_learned.json")) if os.path.exists(f"{OUT}/summary_learned.json") else {}
    allr[name] = res
    json.dump(allr, open(f"{OUT}/summary_learned.json", "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["mix"]))
