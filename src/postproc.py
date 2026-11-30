"""Training-free post-processing on top of trained checkpoints (no retraining):

  1. Seed ensemble: pool the 10 guesses of each of the 3 seeds and fuse overlapping ones
     (score-weighted average of boundaries; score = summed confidence / number of seeds).
  2. CLAP re-ranking: new score = confidence + a * (mean zero-shot CLAP similarity inside the span
     minus outside) + b * (same with the model's own saliency). a, b and the fusion IoU are tuned on val only.

Usage: .venv/bin/python src/postproc.py   ->  results/postproc/summary.json (+ preds for the app)
"""
import glob
import itertools
import json
import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data import AMRDataset, collate, load_jsonl  # noqa: E402
from infer import load_model  # noqa: E402
from losses import cxw_to_xx  # noqa: E402
from metrics import evaluate, iou_cross  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "results/postproc"
os.makedirs(OUT, exist_ok=True)
# ===== SETTINGS: data splits and which model versions to process =====
SPLITS = {"val": ("data/castella/castella_val_release.jsonl", "data/castella"),
          "test": ("data/castella/castella_test_release.jsonl", "data/castella"),
          "real": ("data/realtest/realtest.jsonl", "data/realtest")}
VARIANTS = ["baseline", "full", "full_clap", "baseline_clap"] + ['baseline_sq', 'full_iou', 'full_sq', 'full_sq_iou', 'full_aug', 'full_sq_iou_aug', 'full_pt', 'full_sq_iou_pt', 'full_sq_pt', 'full_sq_iou_aug_pt']
if os.environ.get("PP_VARIANTS"):
    VARIANTS = os.environ["PP_VARIANTS"].split(",")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------ 1. raw predictions per checkpoint
# ===== RUN ONE TRAINED MODEL on a split and cache its raw guesses + saliency (results/postproc/raw_*.pkl) =====
@torch.no_grad()
def export(variant, seed, split):
    path = f"{OUT}/raw_{variant}_s{seed}_{split}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    m, _ = load_model(variant, seed, device=DEV)
    js, d = SPLITS[split]
    ds = AMRDataset(js, f"{d}/clap", f"{d}/clap_text", train=False, sim_dir=f"{d}/clap_sim" if m.clap_prior else None)
    res = {}
    for b in DataLoader(ds, batch_size=100, collate_fn=collate):
        out = m(b["aud"].to(DEV), b["aud_mask"].to(DEV), b["txt"].to(DEV), b["txt_mask"].to(DEV))
        prob = out["pred_logits"].softmax(-1)[..., 0].cpu().numpy()
        spans = cxw_to_xx(out["pred_spans"]).clamp(0, 1).cpu().numpy()
        sal = out["saliency"].cpu().numpy()
        for i, meta in enumerate(b["meta"]):
            L = int(b["aud_mask"][i].sum())
            res[meta["qid"]] = dict(spans=spans[i] * meta["duration"], prob=prob[i], sal=sal[i, :L])
    pickle.dump(res, open(path, "wb"))
    return res


# ===== which training runs (seeds) of a version have finished =====
def seeds_of(variant):
    return sorted(int(p.split("_s")[-1].split("/")[0]) for p in glob.glob(f"results/{variant}_s[123]/summary.json"))


# ------------------------------------------------------------------ 2. fusion + re-ranking
# ===== ENSEMBLE: merge overlapping guesses from several models; agreement adds up the confidence =====
def fuse(cands, n_models, thr):
    """cands: list of (s, e, p). Greedy weighted span fusion."""
    cands = sorted(cands, key=lambda c: -c[2])
    groups = []  # [sum_w*s, sum_w*e, sum_w, members]
    for s, e, p in cands:
        for g in groups:
            gs, ge = g[0] / g[2], g[1] / g[2]
            inter = max(0.0, min(e, ge) - max(s, gs))
            union = max(e, ge) - min(s, gs)
            if union > 0 and inter / union >= thr:
                g[0] += p * s; g[1] += p * e; g[2] += p; g[3] += 1
                break
        else:
            groups.append([p * s, p * e, p, 1])
    return [[g[0] / g[2], g[1] / g[2], g[2] / n_models] for g in groups]


# ===== average of a curve (saliency or CLAP) inside a guess =====
def mass(curve, s, e):
    L = len(curve)
    i, j = int(np.floor(s)), int(np.ceil(e))
    i, j = max(0, min(i, L - 1)), max(i + 1, min(j, L))
    inside = curve[i:j].mean()
    rest = np.concatenate([curve[:i], curve[j:]])
    return float(inside - (rest.mean() if len(rest) else 0.0))


# ===== zero-shot CLAP similarity curve of one question =====
def zsim(split, qid):
    d = SPLITS[split][1]
    return np.load(f"{d}/clap_sim/{qid}.npy")


# ===== ROUND 1 for a split: fuse the models + re-rank with CLAP and saliency mass =====
def predict(raws, split, thr, a, b, topk=10):
    """raws: list of per-seed raw dicts -> {qid: [[s, e, score], ...]} (rounded to 1 s like the official eval)."""
    return {q: combine([r[q] for r in raws], zsim(split, q) if a else None, thr, a, b, topk) for q in raws[0]}


# ===== ROUND 1 for one question (used by the app): fuse + re-rank =====
def combine(outs, z, thr, a, b, topk=10):
    """outs: one raw output per seed for ONE question ({spans (s), prob, sal}); z: z-normalised CLAP similarity."""
    cands = [(float(s), float(e), float(p)) for o in outs for (s, e), p in zip(o["spans"], o["prob"])]
    rows = fuse(cands, len(outs), thr) if len(outs) > 1 else [list(c) for c in cands]
    if a or b:
        sal = np.mean([o["sal"] for o in outs], 0)
        sal = (sal - sal.mean()) / (sal.std() + 1e-6)
        for r in rows:
            r[2] = r[2] + (a * mass(z[: len(sal)], r[0], r[1]) if a else 0) + (b * mass(sal, r[0], r[1]) if b else 0)
    rows = [[float(np.round(s)), float(np.round(e)), c] for s, e, c in rows]
    return sorted(rows, key=lambda r: -r[2])[:topk]


# ===== raw guesses + saliency of one model for one question (used by the app) =====
@torch.no_grad()
def raw_single(model, aud_feat, txt_feat, duration):
    """Raw output of one model for one uploaded recording (same inputs as infer.predict)."""
    from data import l2n
    from infer import clap_similarity
    a = torch.from_numpy(l2n(aud_feat.astype(np.float32)))
    L = a.shape[0]
    st = torch.arange(0, L, 1.0) / L
    a = torch.cat([a, torch.stack([st, st + 1.0 / L], 1)], 1)
    if model.clap_prior:
        s = clap_similarity(aud_feat, txt_feat)
        a = torch.cat([a, torch.from_numpy(((s - s.mean()) / (s.std() + 1e-6)).astype(np.float32))[:, None]], 1)
    t = torch.from_numpy(l2n(txt_feat.astype(np.float32)[:32]))[None]
    dev = next(model.parameters()).device
    out = model(a[None].to(dev), torch.ones(1, L, device=dev), t.to(dev), torch.ones(1, t.shape[1], device=dev))
    return dict(spans=cxw_to_xx(out["pred_spans"][0]).clamp(0, 1).cpu().numpy() * duration,
                prob=out["pred_logits"][0].softmax(-1)[:, 0].cpu().numpy(), sal=out["saliency"][0].cpu().numpy())


# ===== ground-truth moments per split, and scoring =====
GT = {k: {m["qid"]: m["relevant_windows"] for m in load_jsonl(v[0])} for k, v in SPLITS.items()}


def score(preds, split):
    return evaluate(preds, GT[split])


# ===== MAIN: export every run, tune the merge threshold and re-rank weights on validation, score test / real =====
def main():
    torch.set_num_threads(2)
    raw = {}
    for v in VARIANTS:
        for s in seeds_of(v):
            for sp in SPLITS:
                raw[(v, s, sp)] = export(v, s, sp)
            print("exported", v, s, flush=True)

    grid_thr, grid_a, grid_b = [0.5, 0.6, 0.7, 0.8], [0, 0.05, 0.1, 0.2, 0.3, 0.5], [0, 0.05, 0.1, 0.2]
    summary = {}
    for v in VARIANTS:
        ss = seeds_of(v)
        if not ss:
            continue
        R = lambda sp: [raw[(v, s, sp)] for s in ss]
        res = {}
        # single models (mean over seeds), as reference -- same pipeline, no fusion, no re-ranking
        single = {sp: [score(predict([raw[(v, s, sp)]], sp, 0, 0, 0), sp) for s in ss] for sp in ("val", "test", "real")}
        res["single"] = {sp: {k: float(np.mean([x[k] for x in xs])) for k in xs[0]} for sp, xs in single.items()}
        # (1) ensemble: tune fusion IoU on val mAP
        thr = max(grid_thr, key=lambda t: score(predict(R("val"), "val", t, 0, 0), "val")["mAP"])
        res["ensemble"] = dict(thr=thr, **{sp: score(predict(R(sp), sp, thr, 0, 0), sp) for sp in ("val", "test", "real")})
        # (2) re-ranking of single models: tune a, b on val (averaged over seeds)
        def single_rr(sp, a, b):
            xs = [score(predict([raw[(v, s, sp)]], sp, 0, a, b), sp) for s in ss]
            return {k: float(np.mean([x[k] for x in xs])) for k in xs[0]}
        a1, b1 = max(itertools.product(grid_a, grid_b), key=lambda ab: single_rr("val", *ab)["mAP"])
        res["rerank"] = dict(a=a1, b=b1, **{sp: single_rr(sp, a1, b1) for sp in ("val", "test", "real")})
        # (1)+(2)
        best = max(itertools.product(grid_thr, grid_a, grid_b), key=lambda p: score(predict(R("val"), "val", *p), "val")["mAP"])
        res["ensemble_rerank"] = dict(thr=best[0], a=best[1], b=best[2],
                                      **{sp: score(predict(R(sp), sp, *best), sp) for sp in ("val", "test", "real")})
        for sp in ("test", "real"):
            json.dump(predict(R(sp), sp, *best), open(f"{OUT}/preds_{v}_ens_rr_{sp}.json", "w"))
        summary[v] = res
        print(v, json.dumps({k: (r.get("thr"), r.get("a"), r.get("b"), round(r["test"]["R1@0.5"], 2),
                                 round(r["test"]["R1@0.7"], 2), round(r["test"]["mAP"], 2)) for k, r in res.items()}), flush=True)
    old = json.load(open(f"{OUT}/summary.json")) if os.path.exists(f"{OUT}/summary.json") else {}
    old.update(summary)
    json.dump(old, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
