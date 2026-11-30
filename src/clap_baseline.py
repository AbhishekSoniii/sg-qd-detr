"""Zero-shot 'uniform sliding-window CLAP' baseline (from the project proposal).

Each 1 s CLAP window embedding and the query are mapped into CLAP's joint space with CLAP's own
projection heads; cosine similarity over time is smoothed and z-normalised per recording; contiguous
runs above a threshold become candidate moments ranked by mean similarity. Smoothing / threshold /
gap-merging are tuned on CASTELLA val, then applied unchanged to test and to the real-audio set.
"""
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import load_jsonl  # noqa: E402
from metrics import evaluate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ===== load CLAP's projection layers (to compare audio and text in the same space) =====
def projections():
    from infer import clap
    c = clap().clap
    return c.audio_encoder.projection.eval(), c.caption_encoder.projection.eval()


# ===== similarity curve between every second and the question, for a whole split =====
@torch.no_grad()
def similarities(split_jsonl, aud_dir, txt_dir):
    pa, pt = projections()
    out = {}
    cache = {}
    for m in load_jsonl(split_jsonl):
        if m["vid"] not in cache:
            a = torch.from_numpy(np.load(os.path.join(aud_dir, f"{m['vid']}.npz"))["features"][:300].astype(np.float32))
            cache[m["vid"]] = torch.nn.functional.normalize(pa(a), dim=-1)
        t = torch.from_numpy(np.load(os.path.join(txt_dir, f"qid{m['qid']}.npz"))["last_hidden_state"].astype(np.float32))
        q = torch.nn.functional.normalize(pt(t[-1:]), dim=-1)  # GPT2 last-token pooling, as in msclap
        out[m["qid"]] = (cache[m["vid"]] @ q[0]).numpy()
    return out


# ===== TURN A SIMILARITY CURVE INTO MOMENTS: stretches above the threshold become (start, end, score) =====
def localize(sim, dur, k=3, thr=1.0, gap=1, topk=10):
    s = np.convolve(sim, np.ones(k) / k, mode="same") if k > 1 else sim
    z = (s - s.mean()) / (s.std() + 1e-6)
    on = z > thr
    segs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and (on[j + 1] or (gap and any(on[j + 1: j + 2 + gap]))):
                j += 1
            segs.append([float(i), float(min(j + 1, dur)), float(z[i:j + 1].mean())])
            i = j + 1
        else:
            i += 1
    if not segs:
        a = int(z.argmax())
        segs = [[float(max(0, a - 2)), float(min(dur, a + 3)), float(z[a])]]
    return sorted(segs, key=lambda r: -r[2])[:topk]


# ===== run the zero-shot method on a split =====
def run(split_jsonl, aud_dir, txt_dir, params):
    sims = similarities(split_jsonl, aud_dir, txt_dir)
    meta = {m["qid"]: m for m in load_jsonl(split_jsonl)}
    preds = {q: localize(s, meta[q]["duration"], **params) for q, s in sims.items()}
    return evaluate(preds, {q: m["relevant_windows"] for q, m in meta.items()}), preds


# ===== tune the threshold on validation, then score test and real audio =====
def main():
    torch.set_num_threads(4)
    D = os.path.join(ROOT, "data", "castella")
    sims = similarities(f"{D}/castella_val_release.jsonl", f"{D}/clap", f"{D}/clap_text")
    meta = {m["qid"]: m for m in load_jsonl(f"{D}/castella_val_release.jsonl")}
    gts = {q: m["relevant_windows"] for q, m in meta.items()}
    best = (-1, None)
    for k, thr, gap in itertools.product([1, 3, 5, 9], [0.0, 0.5, 1.0, 1.5, 2.0], [0, 1, 2, 4]):
        p = dict(k=k, thr=thr, gap=gap)
        r = evaluate({q: localize(s, meta[q]["duration"], **p) for q, s in sims.items()}, gts)
        if r["mAP"] > best[0]:
            best = (r["mAP"], p, r)
    print("best val params", best[1], {k: round(v, 2) for k, v in best[2].items()})
    test, test_preds = run(f"{D}/castella_test_release.jsonl", f"{D}/clap", f"{D}/clap_text", best[1])
    R = os.path.join(ROOT, "data", "realtest")
    real, real_preds = run(f"{R}/realtest.jsonl", f"{R}/clap", f"{R}/clap_text", best[1])
    print("test", {k: round(v, 2) for k, v in test.items()})
    print("realtest", {k: round(v, 2) for k, v in real.items()})
    os.makedirs(os.path.join(ROOT, "results", "clap_zeroshot"), exist_ok=True)
    json.dump(dict(params=best[1], val=best[2], test=test, realtest=real),
              open(os.path.join(ROOT, "results", "clap_zeroshot", "summary.json"), "w"), indent=1)
    json.dump(dict(test=test_preds, realtest=real_preds),
              open(os.path.join(ROOT, "results", "clap_zeroshot", "preds.json"), "w"))


if __name__ == "__main__":
    main()
