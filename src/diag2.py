"""Where do the remaining errors come from? Candidate-pool recall and saliency coverage (CASTELLA val+test)."""
import json, pickle, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import postproc as P
from clap_baseline import localize
from metrics import iou_cross

# ===== ERROR ANALYSIS: how often a correct moment is among the decoder guesses, the saliency stretches, or both =====
S = json.load(open("results/postproc/summary.json"))["full"]["ensemble_rerank"]
for sp in ("val", "test"):
    raws = [pickle.load(open(f"results/postproc/raw_full_s{s}_{sp}.pkl", "rb")) for s in (1, 2, 3)]
    gt = P.GT[sp]
    st = dict(det1=[], det10=[], all_det30=[], salseg=[], clapseg=[], union=[], salpeak_in_gt=[], clappeak_in_gt=[], gtlen=[])
    for q, g in gt.items():
        outs = [r[q] for r in raws]
        z = P.zsim(sp, q)
        sal = np.mean([o["sal"] for o in outs], 0)
        L = len(sal); dur = L
        det = P.combine(outs, z, S["thr"], S["a"], S["b"], 10)
        allc = [[s, e] for o in outs for s, e in o["spans"]]
        szs = (sal - sal.mean()) / (sal.std() + 1e-6)
        salseg = localize(szs, dur, k=1, thr=1.0, gap=1, topk=10)
        clapseg = localize(z[:L], dur, k=3, thr=1.0, gap=1, topk=10)
        hit = lambda c: (iou_cross([x[:2] for x in c], g).max() >= 0.5) if len(c) else False
        st["det1"].append(hit(det[:1])); st["det10"].append(hit(det)); st["all_det30"].append(hit(allc))
        st["salseg"].append(hit(salseg)); st["clapseg"].append(hit(clapseg)); st["union"].append(hit(det + salseg + clapseg))
        ins = np.zeros(L, bool)
        for s, e in g: ins[int(s):int(np.ceil(e))] = True
        st["salpeak_in_gt"].append(ins[int(sal.argmax())]); st["clappeak_in_gt"].append(ins[int(z[:L].argmax())])
    print(sp, {k: round(100 * float(np.mean(v)), 1) for k, v in st.items() if v})
