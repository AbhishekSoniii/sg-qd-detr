"""Round 2 of training-free post-processing (builds on postproc.py; all weights tuned on val only).

  A. Proposal pooling: the decoder's (fused) guesses + segments cut directly from the saliency curve and from the
     zero-shot CLAP curve. Error analysis: the right moment is in the decoder's top 10 for ~58% of test questions,
     but in the pooled set for ~74%.
  B. One score for every candidate: decoder confidence (or the best overlapping decoder confidence for a cut
     segment) + a * CLAP mass + b * saliency mass + c * [is a cut segment]; then duplicate removal (IoU > nms).
  C. Boundary snapping: the top guess's edges are moved toward where the saliency curve crosses the half-peak level
     (blend factor r, 0 = off).

Usage: .venv/bin/python src/postproc2.py [variant ...]   (needs results/postproc/raw_*.pkl from postproc.py)
"""
import itertools
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import postproc as P  # noqa: E402
from clap_baseline import localize  # noqa: E402
from metrics import iou_cross  # noqa: E402

OUT = "results/postproc"


# ===== overlap between two spans =====
def iou1(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


# ===== optionally snap the top answer's edges to where saliency drops (off in the final system) =====
def snap(s, e, p, r):
    """Move edges of [s, e) toward the half-peak crossing of curve p (blend r)."""
    if r <= 0:
        return s, e
    L = len(p)
    i, j = int(max(0, min(L - 1, np.floor(s)))), int(max(1, min(L, np.ceil(e))))
    if j <= i:
        return s, e
    pk = i + int(np.argmax(p[i:j]))
    thr = (p[pk] + p.mean()) / 2
    lo = pk
    while lo > 0 and p[lo - 1] >= thr:
        lo -= 1
    hi = pk + 1
    while hi < L and p[hi] >= thr:
        hi += 1
    return (1 - r) * s + r * lo, (1 - r) * e + r * hi


# ===== ROUND 2 CANDIDATES: merged decoder guesses + stretches cut from the saliency and CLAP curves =====
def candidates(outs, z, thr_fuse):
    """-> list of [s, e, det_score, is_cut], saliency curve (sigmoid, seed-averaged), z-scored saliency."""
    fused = P.fuse([(float(s), float(e), float(p)) for o in outs for (s, e), p in zip(o["spans"], o["prob"])],
                   len(outs), thr_fuse)
    sal_logit = np.mean([o["sal"] for o in outs], 0)
    L = len(sal_logit)
    sal_z = (sal_logit - sal_logit.mean()) / (sal_logit.std() + 1e-6)
    cut = localize(sal_z, L, k=1, thr=1.0, gap=1, topk=5) + localize(z[:L], L, k=3, thr=1.0, gap=1, topk=5)
    rows = [[s, e, p, 0.0] for s, e, p in fused]
    for s, e, _ in cut:
        best = max([p for fs, fe, p in fused if iou1((s, e), (fs, fe)) >= 0.5], default=0.0)
        rows.append([s, e, best, 1.0])
    return rows, 1 / (1 + np.exp(-sal_logit)), sal_z


# ===== ROUND 2 SCORE: confidence + a*CLAP mass + b*saliency mass + c*is_cut -> remove near-duplicates -> top 10 =====
def rank(rows, z, sal_z, a, b, c, nms, r, sal_p, topk=10):
    L = len(sal_z)
    scored = [[s, e, d + a * P.mass(z[:L], s, e) + b * P.mass(sal_z, s, e) + c * cut] for s, e, d, cut in rows]
    scored.sort(key=lambda x: -x[2])
    keep = []
    for x in scored:
        if all(iou1(x, k) <= nms for k in keep):
            keep.append(x)
        if len(keep) == topk:
            break
    if keep and r > 0:
        s, e = snap(keep[0][0], keep[0][1], sal_p, r)
        keep[0] = [s, e, keep[0][2]]
    return [[float(np.round(s)), float(np.round(e)), float(sc)] for s, e, sc in keep]


# ===== ENSEMBLE GROUPS: which models are in mix / mix_all / mix_new (final, 24 models) / mix_pt / mix_top =====
def members(variant):
    """'mix' = every finished checkpoint of baseline, full, baseline_clap, full_clap (cross-model ensemble)."""
    groups = {"mix": ["baseline", "full", "baseline_clap", "full_clap"],
              "mix_all": ["baseline", "full", "baseline_clap", "full_clap"] + P.VARIANTS[4:],
              "mix_new": [v for v in P.VARIANTS[4:]],
              "mix_pt": [v for v in P.VARIANTS if v.endswith("_pt")],                       # pre-trained models only
              "mix_top": ["full_sq_iou_aug"] + [v for v in P.VARIANTS if v.endswith("_pt")]}  # strongest families
    vs = groups.get(variant, [variant])
    return [(v, s) for v in vs for s in P.seeds_of(v)]


# ===== load the cached outputs of all members and build the candidates of every question =====
def prepare(variant, seeds, split, thr_fuse):
    raws = [pickle.load(open(f"{OUT}/raw_{v}_s{s}_{split}.pkl", "rb")) for v, s in members(variant)]
    prep = {}
    for q in raws[0]:
        z = P.zsim(split, q)
        rows, sal_p, sal_z = candidates([r[q] for r in raws], z, thr_fuse)
        prep[q] = (rows, z, sal_z, sal_p)
    return prep


# ===== score every question with the given weights =====
def run(prep, a, b, c, nms, r):
    return {q: rank(rows, z, sal_z, a, b, c, nms, r, sal_p) for q, (rows, z, sal_z, sal_p) in prep.items()}


# ===== MAIN: tune the weights on validation (grid search), score test and real audio, save predictions =====
def main(variants):
    summ = json.load(open(f"{OUT}/summary.json"))
    res_all = json.load(open(f"{OUT}/summary2.json")) if os.path.exists(f"{OUT}/summary2.json") else {}
    for v in variants:
        seeds = P.seeds_of(v)
        thr_fuse = summ[v]["ensemble_rerank"]["thr"] if v in summ else 0.7
        prep = {sp: prepare(v, seeds, sp, thr_fuse) for sp in ("val", "test", "real")}
        # stage 1: scoring weights (no snapping), stage 2: nms + snapping -- all on val mAP
        grid1 = list(itertools.product([0, 0.1, 0.2, 0.3, 0.5], [0, 0.1, 0.2, 0.3], [-0.2, -0.1, -0.05, 0, 0.05]))
        a, b, c = max(grid1, key=lambda g: P.score(run(prep["val"], *g, 0.7, 0), "val")["mAP"])
        nms, r = max(itertools.product([0.5, 0.6, 0.7, 0.8, 1.0], [0, 0.25, 0.5, 0.75]),
                     key=lambda g: (lambda m: m["mAP"] + m["R1@0.7"] / 4)(P.score(run(prep["val"], a, b, c, *g), "val")))
        res = dict(a=a, b=b, c=c, nms=nms, r=r, thr=thr_fuse, n_models=len(members(v)))
        for sp in ("val", "test", "real"):
            preds = run(prep[sp], a, b, c, nms, r)
            res[sp] = P.score(preds, sp)
            if sp != "val":
                json.dump(preds, open(f"{OUT}/preds_{v}_round2_{sp}.json", "w"))
        # ablate: without cut proposals / without snapping (same weights)
        noc = {q: ([x for x in rows if not x[3]], z, sz, sp_) for q, (rows, z, sz, sp_) in prep["test"].items()}
        res["test_no_cut_proposals"] = P.score(run(noc, a, b, 0, nms, r), "test")
        res["test_no_snap"] = P.score(run(prep["test"], a, b, c, nms, 0), "test")
        res_all[v] = res
        t = res["test"]
        print(v, dict(a=a, b=b, c=c, nms=nms, r=r), "test R1@.5 %.2f R1@.7 %.2f mAP %.2f | real R1@.5 %.0f R1@.7 %.0f"
              % (t["R1@0.5"], t["R1@0.7"], t["mAP"], res["real"]["R1@0.5"], res["real"]["R1@0.7"]),
              "| no-cut R1@.5 %.2f mAP %.2f | no-snap R1@.7 %.2f" % (res["test_no_cut_proposals"]["R1@0.5"],
                                                                 res["test_no_cut_proposals"]["mAP"], res["test_no_snap"]["R1@0.7"]),
              flush=True)
        json.dump(res_all, open(f"{OUT}/summary2.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["full", "baseline"])
