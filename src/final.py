"""Final assembly: every finished checkpoint -> post-processing -> ensemble choice (on val) -> learned re-ranker ->
significance tests -> results/postproc/final.json + final_system.json (used by the app).

Usage: .venv/bin/python src/final.py
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = sys.executable
# ===== (1) which model versions have finished runs =====
ALL = ["baseline", "full", "full_clap", "baseline_clap", "baseline_sq", "full_iou", "full_sq", "full_sq_iou",
       "full_aug", "full_sq_iou_aug", "full_pt", "full_sq_iou_pt", "full_sq_pt", "full_sq_iou_aug_pt"]
done = [v for v in ALL if glob.glob(f"results/{v}_s[0-9]/summary.json")]
print("variants with finished runs:", done, flush=True)
# FINAL_RECOMPUTE: only these variants are (re)tuned per-variant; the rest reuse their cached summary entries
recompute = [v for v in os.environ.get("FINAL_RECOMPUTE", ",".join(done)).split(",") if v in done]
env = dict(os.environ, PP_VARIANTS=",".join(done))


# ===== helper: run another script and stop if it fails =====
def sh(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([PY, *args], check=True, env=env)


# ===== (2) round 1 + round 2 post-processing for every version and every ensemble =====
env["PP_VARIANTS"] = ",".join(recompute)
sh("src/postproc.py")                                     # raw exports + round-1 (ensemble + re-rank) per variant
env["PP_VARIANTS"] = ",".join(done)
ens = ["mix", "mix_all"] + (["mix_new"] if any(v in done for v in ALL[4:]) else []) + \
      (["mix_pt", "mix_top"] if any(v.endswith("_pt") for v in done) else [])
if os.environ.get("FINAL_SKIP_ENS") != "1":
    cached = os.environ.get("FINAL_ENS_CACHED", "").split(",")   # ensembles whose members did not change
    sh("src/postproc2.py", *recompute, *[e for e in ens if e not in cached])  # round-2 per variant + ensembles
else:
    sh("src/postproc2.py", *recompute)
    sys.exit(0)
# ===== (3) pick the ensemble with the best validation score =====
S2 = json.load(open("results/postproc/summary2.json"))
key = lambda m: m["mAP"] + m["R1@0.7"] / 4
best_ens = max(ens, key=lambda e: key(S2[e]["val"]))
print("ensemble chosen on val:", best_ens, {e: round(key(S2[e]["val"]), 2) for e in ens}, flush=True)
# ===== (4) try the learned re-ranker; use it only if it beats the hand-tuned score on validation =====
sh("src/rerank_learned.py", best_ens)
L = json.load(open("results/postproc/summary_learned.json"))[best_ens]
use_learned = key(L["val_cv"]) > key(S2[best_ens]["val"])  # learned (cross-validated) vs linear (in-sample) on val

sys.path.insert(0, "src")
import postproc2 as P2  # noqa: E402
from data import load_jsonl  # noqa: E402
from metrics import iou_cross  # noqa: E402

# ===== (5) save the final system (members + weights) for the app =====
members = P2.members(best_ens)
json.dump(dict(name=best_ens, members=members, thr=S2[best_ens]["thr"], nms=S2[best_ens]["nms"],
               a=S2[best_ens]["a"], b=S2[best_ens]["b"], c=S2[best_ens]["c"], r=S2[best_ens]["r"],
               learned=f"results/postproc/reranker_{best_ens}.pkl" if use_learned else None),
          open("results/postproc/final_system.json", "w"), indent=1)

# ------------------------------------------------------------------ significance (paired bootstrap, top-1 IoU)
# ===== (6) significance tests: paired bootstrap vs the single baseline =====
meta = {m["qid"]: m for m in load_jsonl("data/castella/castella_test_release.jsonl")}
qs = sorted(meta)
top1 = lambda pr: np.array([iou_cross([pr[q][0][:2]], meta[q]["relevant_windows"])[0].max() for q in qs])
single = lambda v: np.array([top1(json.load(open(p))) for p in sorted(glob.glob(f"results/{v}_s[0-9]/test_preds.json"))
                             if os.path.exists(p.replace("test_preds.json", "summary.json"))])
rng = np.random.default_rng(0)


def boot(a, b):
    d = a - b
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    return dict(diff=100 * float(d.mean()), ci_lo=100 * float(np.percentile(bs, 2.5)),
                ci_hi=100 * float(np.percentile(bs, 97.5)), p_le_0=float((bs <= 0).mean()))


base = single("baseline")
final_preds = json.load(open(f"results/postproc/preds_{best_ens}_{'learned' if use_learned else 'round2'}_test.json"))
ft = top1(final_preds)
sig = {"final_vs_baseline_single": {f"R1@{t}": boot((ft >= t).astype(float), (base >= t).mean(0)) for t in (0.5, 0.7)}}
for v in done:
    if v != "baseline":
        x = single(v)
        sig[f"{v}_vs_baseline_single"] = {f"R1@{t}": boot((x >= t).mean(0), (base >= t).mean(0)) for t in (0.5, 0.7)}
# ===== (7) save final.json, then rebuild the tables and the report =====
res = dict(final=best_ens, learned=use_learned,
           test=(L["test"] if use_learned else S2[best_ens]["test"]), real=(L["real"] if use_learned else S2[best_ens]["real"]),
           val=(L["val_cv"] if use_learned else S2[best_ens]["val"]), n_models=len(members),
           top1_miss_rate=float((ft == 0).mean()), significance=sig, variants=done)
json.dump(res, open("results/postproc/final.json", "w"), indent=1)
print("FINAL", best_ens, "learned" if use_learned else "linear", {k: round(res["test"][k], 2) for k in ("R1@0.5", "R1@0.7", "mAP", "mIoU")},
      "| real", {k: round(res["real"][k], 1) for k in ("R1@0.5", "R1@0.7", "mAP")}, flush=True)
sh("src/aggregate.py")
sh("src/make_report.py")
