"""Aggregate all runs -> results/table.md, results/table.json, figures/*.png.

Includes: CASTELLA test (mean ± std over seeds), real-audio test set, zero-shot CLAP baseline,
official DCASE 2026 Task 6 QD-DETR numbers, and a paired bootstrap test of ours vs baseline.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from data import load_jsonl  # noqa: E402
from metrics import evaluate, iou_cross  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# ===== SETTINGS: metrics, row order, display names, official baseline numbers =====
KEYS = ["R1@0.3", "R1@0.5", "R1@0.7", "mAP@0.5", "mAP@0.75", "mAP", "mIoU"]
ORDER = ["baseline", "t2v", "salbias", "mass", "score", "mass_score", "full", "full_detach", "baseline_clap", "full_clap"] + ['baseline_sq', 'full_iou', 'full_sq', 'full_sq_iou', 'full_aug', 'full_sq_iou_aug', 'full_pt', 'full_sq_iou_pt', 'full_sq_pt', 'full_sq_iou_aug_pt']
NAMES = {"baseline": "QD-DETR (our re-implementation)", "t2v": "+ (3) cross-attention changes",
         "salbias": "+ (1a) saliency bias in decoder", "mass": "+ (2) saliency-mass heads",
         "score": "+ (1b) saliency-mass scoring", "mass_score": "+ (1)+(2) decoder interaction",
         "full": "SG-QD-DETR: (1)+(2)+(3)", "full_detach": "SG-QD-DETR, saliency detached",
         "baseline_clap": "QD-DETR + CLAP prior", "full_clap": "SG-QD-DETR + CLAP prior", "baseline_sq": "QD-DETR + saliency-seeded queries", "full_iou": "SG-QD-DETR + IoU-aware confidence", "full_sq": "SG-QD-DETR + saliency-seeded queries", "full_sq_iou": "SG-QD-DETR + seeded queries + IoU-aware", "full_aug": "SG-QD-DETR + distractor-splicing augmentation", "full_sq_iou_aug": "SG-QD-DETR + seeded + IoU + augmentation", "full_pt": "SG-QD-DETR, pre-trained on Clotho-Moment", "full_sq_iou_pt": "SG-QD-DETR + seeded + IoU, pre-trained", "full_sq_pt": "SG-QD-DETR + seeded queries, pre-trained", "full_sq_iou_aug_pt": "SG-QD-DETR + seeded + IoU + augmentation, pre-trained"}
OFFICIAL = {"R1@0.5": 23.16, "R1@0.7": 10.32, "mAP@0.5": 20.34, "mAP@0.75": 6.96, "mAP": 9.11}

runs = defaultdict(list)
for p in sorted(glob.glob("results/*_s*/summary.json")):
    s = json.load(open(p))
    runs[s["variant"]].append(s)


# ---------------------------------------------------------------- real-audio test set
# ===== score one run on the real-audio test =====
@torch.no_grad()
def realtest_metrics(variant, seed):
    from infer import load_model, predict
    m, _ = load_model(variant, seed)
    R = "data/realtest"
    meta = load_jsonl(f"{R}/realtest.jsonl")
    preds = {}
    for q in meta:
        a = np.load(f"{R}/clap/{q['vid']}.npz")["features"]
        t = np.load(f"{R}/clap_text/qid{q['qid']}.npz")["last_hidden_state"]
        preds[q["qid"]] = predict(m, a, t, duration=q["duration"], topk=10)[0]
    return evaluate(preds, {q["qid"]: q["relevant_windows"] for q in meta}), preds


table = {}
# ===== COLLECT: read every run's summary.json and average over seeds =====
for v in ORDER:
    if v not in runs:
        continue
    rs = sorted(runs[v], key=lambda r: r["seed"])
    m = {k: (float(np.mean([r["best"]["test"][k] for r in rs])), float(np.std([r["best"]["test"][k] for r in rs])))
         for k in KEYS}
    rt = [realtest_metrics(v, r["seed"])[0] for r in rs]
    m["real"] = {k: (float(np.mean([x[k] for x in rt])), float(np.std([x[k] for x in rt]))) for k in KEYS}
    m["val_mAP"] = float(np.mean([r["best"]["val"]["mAP"] for r in rs]))
    m["n"] = len(rs)
    m["params_M"] = rs[0]["params"] / 1e6
    m["infer_ms_per_query"] = float(np.mean([r["test_infer_s"] for r in rs])) / 1347 * 1000
    m["best_epoch"] = float(np.mean([r["best"]["epoch"] for r in rs]))
    m["seeds"] = {r["seed"]: {k: r["best"]["test"][k] for k in KEYS} for r in rs}
    table[v] = m

zs = json.load(open("results/clap_zeroshot/summary.json"))


# ---------------------------------------------------------------- paired bootstrap (ours vs baseline)
# ===== top-1 overlap per test question for each run (input of the bootstrap) =====
def per_query_top1_iou(variant):
    meta = {m["qid"]: m for m in load_jsonl("data/castella/castella_test_release.jsonl")}
    mats = []
    for p in sorted(glob.glob(f"results/{variant}_s[0-9]/test_preds.json")):
        if not os.path.exists(os.path.join(os.path.dirname(p), "summary.json")):
            continue  # run still training
        pr = json.load(open(p))
        mats.append([iou_cross([pr[q][0][:2]], meta[q]["relevant_windows"])[0].max() for q in sorted(meta)])
    return np.array(mats) if mats else None  # (seeds, queries)


# ===== SIGNIFICANCE: paired bootstrap - is version A really better than B? =====
def bootstrap(a_v, b_v, thr, n=5000, seed=0):
    a, b = per_query_top1_iou(a_v), per_query_top1_iou(b_v)
    if a is None or b is None:
        return None
    if thr:  # per query: fraction of seeds whose top-1 hits IoU >= thr (mean over seeds == reported R1)
        a, b = (a >= thr).mean(0), (b >= thr).mean(0)
    else:
        a, b = a.mean(0), b.mean(0)
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return dict(diff=100 * float(d.mean()), ci_lo=100 * float(np.percentile(boots, 2.5)),
                ci_hi=100 * float(np.percentile(boots, 97.5)), p_le_0=float((boots <= 0).mean()))


sig = {}
for ours in ("full", "full_clap", "mass_score", "full_sq_iou", "full_pt", "full_sq_iou_pt", "full_aug", "full_sq_pt", "full_sq_iou_aug_pt", "full_sq_iou_aug"):
    if ours in table and "baseline" in table:
        sig[ours] = {"mIoU": bootstrap(ours, "baseline", None), "R1@0.5": bootstrap(ours, "baseline", 0.5),
                     "R1@0.7": bootstrap(ours, "baseline", 0.7)}

json.dump(dict(table=table, zero_shot=zs, official=OFFICIAL, significance=sig), open("results/table.json", "w"), indent=1)

# ---------------------------------------------------------------- markdown tables
f2 = lambda x: f"{x[0]:.2f} ± {x[1]:.2f}"
# ===== BUILD TABLES + FIGURES: main table, real-audio table, significance table =====
L = ["### CASTELLA test (1,347 queries; mean ± std over seeds)", "",
     "| Model | seeds | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP | mIoU | Params | ms/query |",
     "|---|---|---|---|---|---|---|---|---|---|",
     f"| Official DCASE'26 QD-DETR (CASTELLA only, reported) | - | {OFFICIAL['R1@0.5']:.2f} | {OFFICIAL['R1@0.7']:.2f} | "
     f"{OFFICIAL['mAP@0.5']:.2f} | {OFFICIAL['mAP@0.75']:.2f} | {OFFICIAL['mAP']:.2f} | - | - | - |",
     f"| Zero-shot sliding-window CLAP (no training) | - | {zs['test']['R1@0.5']:.2f} | {zs['test']['R1@0.7']:.2f} | "
     f"{zs['test']['mAP@0.5']:.2f} | {zs['test']['mAP@0.75']:.2f} | {zs['test']['mAP']:.2f} | {zs['test']['mIoU']:.2f} | 0 | - |"]
for v, m in table.items():
    L.append(f"| {NAMES[v]} | {m['n']} | {f2(m['R1@0.5'])} | {f2(m['R1@0.7'])} | {f2(m['mAP@0.5'])} | "
             f"{f2(m['mAP@0.75'])} | {f2(m['mAP'])} | {f2(m['mIoU'])} | {m['params_M']:.2f}M | {m['infer_ms_per_query']:.2f} |")
L += ["", "### Real-audio test (12 two-minute recordings, 24 queries, ESC-50 events with known timestamps)", "",
      "| Model | R1@0.3 | R1@0.5 | R1@0.7 | mAP | mIoU |", "|---|---|---|---|---|---|",
      f"| Zero-shot sliding-window CLAP | {zs['realtest']['R1@0.3']:.2f} | {zs['realtest']['R1@0.5']:.2f} | "
      f"{zs['realtest']['R1@0.7']:.2f} | {zs['realtest']['mAP']:.2f} | {zs['realtest']['mIoU']:.2f} |"]
for v, m in table.items():
    r = m["real"]
    L.append(f"| {NAMES[v]} | {f2(r['R1@0.3'])} | {f2(r['R1@0.5'])} | {f2(r['R1@0.7'])} | {f2(r['mAP'])} | {f2(r['mIoU'])} |")
if sig:
    L += ["", "### Paired bootstrap vs our QD-DETR baseline (CASTELLA test, per-query, seed-averaged, 5,000 resamples)", "",
          "| Model | metric | difference (points) | 95% CI | P(diff ≤ 0) |", "|---|---|---|---|---|"]
    for v, d in sig.items():
        for k, s in d.items():
            if s:
                L.append(f"| {NAMES[v]} | {k} | {s['diff']:+.2f} | [{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}] | {s['p_le_0']:.3f} |")
open("results/table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ---------------------------------------------------------------- figures
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 9})
vs = list(table)
ks = ["R1@0.5", "R1@0.7", "mAP"]
fig, ax = plt.subplots(figsize=(10, 3.8))
w = 0.85 / (len(vs) + 2)
cols = list(plt.cm.tab10(np.arange(10))) + [plt.cm.Set2(0)]
series = [("Official QD-DETR (reported)", [OFFICIAL[k] for k in ks], [0] * 3, "#bbbbbb"),
          ("Zero-shot CLAP", [zs["test"][k] for k in ks], [0] * 3, "#2ca02c")]
series += [(NAMES[v], [table[v][k][0] for k in ks], [table[v][k][1] for k in ks], cols[i % 10]) for i, v in enumerate(vs)]
for i, (n, mu, sd, c) in enumerate(series):
    ax.bar(np.arange(3) + i * w - 0.425 + w / 2, mu, w, yerr=sd, label=n, color=c, capsize=2)
ax.set_xticks(range(3), ks)
ax.set_ylabel("CASTELLA test (%)")
ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("figures/main_results.png", dpi=160)

fig, ax = plt.subplots(figsize=(6.5, 3.2))
for v, c in [("baseline", "tab:gray"), ("full", "tab:blue"), ("full_clap", "tab:red")]:
    curves = [[r["val"]["mAP"] for r in json.load(open(p))] for p in glob.glob(f"results/{v}_s[0-9]/history.json")]
    if curves:
        n = min(map(len, curves))
        arr = np.array([c_[:n] for c_ in curves])
        ax.plot(arr.mean(0), color=c, label=NAMES[v])
        ax.fill_between(range(n), arr.min(0), arr.max(0), color=c, alpha=0.15)
ax.set_xlabel("epoch"); ax.set_ylabel("val mAP (%)")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/val_curves.png", dpi=160)

fig, ax = plt.subplots(figsize=(6.5, 3.2))
names = ["Zero-shot CLAP"] + [NAMES[v] for v in vs]
vals = [zs["realtest"]["R1@0.5"]] + [table[v]["real"]["R1@0.5"][0] for v in vs]
errs = [0] + [table[v]["real"]["R1@0.5"][1] for v in vs]
ax.barh(range(len(names)), vals, xerr=errs, color=["#2ca02c"] + [cols[i % 10] for i in range(len(vs))])
ax.set_yticks(range(len(names)), names, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Real-audio test R1@0.5 (%)"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/realtest.png", dpi=160)
print("figures written")
