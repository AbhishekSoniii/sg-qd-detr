"""Saliency-guided zoom-in (adaptive temporal search, T*-style), training-free.

Stage 1: whole recording -> ranked candidates (postproc2: decoder guesses + saliency/CLAP segments, re-ranked).
Stage 2: for the top-N candidates, cut a window around each (zoom in), run the same models again on that window
only, and use what they say there:
  * verification: candidates the zoomed pass also finds get a bonus (g * zoomed confidence),
  * new candidates: the zoomed pass's own top guesses are added (score h * zoomed confidence + bonus).
g, h, N and the window size are tuned on val.  Usage: .venv/bin/python src/zoom.py [variant]
"""
import itertools
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import postproc as P  # noqa: E402
import postproc2 as P2  # noqa: E402
from infer import load_model  # noqa: E402

OUT = "results/postproc"
DIRS = {"val": "data/castella", "test": "data/castella", "real": "data/realtest"}


# ===== ZOOM-IN (tested, did not help): re-run the models on a short window around the top guesses =====
def zoom_outputs(models, split, prep, params, N=3, win=(60, 4)):
    """For each question, top-N stage-1 candidates -> windows -> raw outputs of every model (spans in seconds)."""
    meta = {m["qid"]: m for m in P.load_jsonl(P.SPLITS[split][0])}
    res = {}
    for q, (rows, z, sal_z, sal_p) in prep.items():
        m = meta[q]
        aud = np.load(f"{DIRS[split]}/clap/{m['vid']}.npz")["features"][:300]
        txt = np.load(f"{DIRS[split]}/clap_text/qid{q}.npz")["last_hidden_state"]
        L = len(aud)
        top = P2.run({q: prep[q]}, *params)[q][:N]
        wins = []
        for s, e, _ in top:
            half = max(win[0], win[1] * (e - s)) / 2
            c = (s + e) / 2
            ws, we = int(max(0, c - half)), int(min(L, c + half))
            if we - ws < 5 or (ws == 0 and we == L):
                continue
            outs = [P.raw_single(mod, aud[ws:we], txt, we - ws) for mod in models]
            fused = P.fuse([(float(a) + ws, float(b) + ws, float(p)) for o in outs for (a, b), p in zip(o["spans"], o["prob"])],
                           len(outs), 0.7)
            wins.append(sorted(fused, key=lambda r: -r[2])[:5])
        res[q] = wins
    return res


# ===== reward guesses that the zoomed pass confirms =====
def rerank(prep_q, zoom_q, params, g, h):
    rows, z, sal_z, sal_p = prep_q
    a, b, c, nms, r = params
    zc = [x for w in zoom_q for x in w]
    new = []
    for s, e, d, cut in rows:
        bonus = max([p for zs, ze, p in zc if P2.iou1((s, e), (zs, ze)) >= 0.5], default=0.0)
        new.append([s, e, d + g * bonus, cut])
    for zs, ze, p in zc:
        new.append([zs, ze, h * p + g * p, 0.0])
    return P2.rank(new, z, sal_z, a, b, c, nms, r, sal_p)


# ===== tune on validation, then score test and real audio =====
def main(v="full"):
    torch.set_num_threads(4)
    S2 = json.load(open(f"{OUT}/summary2.json"))[v]
    params = (S2["a"], S2["b"], S2["c"], S2["nms"], S2["r"])
    models = [load_model(vv, s)[0] for vv, s in P2.members(v)]
    assert not any(m.clap_prior for m in models), "zoom pass implemented for models without the CLAP input channel"
    prep = {sp: P2.prepare(v, None, sp, S2["thr"]) for sp in ("val", "test", "real")}
    best = None
    for N, win in [(3, (60, 4)), (3, (30, 3))]:
        zv = zoom_outputs(models, "val", prep["val"], params, N, win)
        for g, h in itertools.product([0, 0.25, 0.5, 1.0], [0, 0.25, 0.5, 1.0]):
            sc = P.score({q: rerank(prep["val"][q], zv[q], params, g, h) for q in zv}, "val")
            key = sc["mAP"] + sc["R1@0.7"] / 4
            if best is None or key > best[0]:
                best = (key, N, win, g, h, sc)
        print("val", N, win, "best so far", best[1:5], round(best[5]["mAP"], 2), flush=True)
    _, N, win, g, h, scv = best
    res = dict(N=N, win=win, g=g, h=h, val=scv, val_stage1=P.score(P2.run(prep["val"], *params), "val"))
    for sp in ("test", "real"):
        zs = zoom_outputs(models, sp, prep[sp], params, N, win)
        preds = {q: rerank(prep[sp][q], zs[q], params, g, h) for q in zs}
        res[sp] = P.score(preds, sp)
        res[sp + "_stage1"] = P.score(P2.run(prep[sp], *params), sp)
        json.dump(preds, open(f"{OUT}/preds_{v}_zoom_{sp}.json", "w"))
    allz = json.load(open(f"{OUT}/summary_zoom.json")) if os.path.exists(f"{OUT}/summary_zoom.json") else {}
    allz[v] = res
    json.dump(allz, open(f"{OUT}/summary_zoom.json", "w"), indent=1)
    for sp in ("val", "test", "real"):
        a1, a2 = res[sp + "_stage1"], res[sp]
        print(v, sp, "stage1 R1@.5 %.2f R1@.7 %.2f mAP %.2f -> zoom R1@.5 %.2f R1@.7 %.2f mAP %.2f" % (
            a1["R1@0.5"], a1["R1@0.7"], a1["mAP"], a2["R1@0.5"], a2["R1@0.7"], a2["mAP"]), "| N,win,g,h", N, win, g, h)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["full"]))
