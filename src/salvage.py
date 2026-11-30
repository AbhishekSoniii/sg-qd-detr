"""Recover runs whose HPC job was killed/requeued before epoch 200: the best-so-far checkpoint (chosen on val, as usual)
is re-scored on val and test and a summary.json is written, marked salvaged=True with the last epoch reached.

Usage: .venv/bin/python src/salvage.py run_dir [run_dir ...]      e.g. t2v_s2
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data import AMRDataset, collate  # noqa: E402
from infer import load_model  # noqa: E402
from train import FLAGS, predict  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# ===== for each stopped run: re-score its best checkpoint on val / test and write a summary marked 'salvaged' =====
for r in sys.argv[1:]:
    v, s = r.rsplit("_s", 1)
    s = int(s)
    if os.path.exists(f"results/{r}/summary.json"):
        print("skip (has summary)", r)
        continue
    m, _ = load_model(v, s, device=dev)
    sim = "data/castella/clap_sim" if m.clap_prior else None
    D = lambda sp: DataLoader(AMRDataset(f"data/castella/castella_{sp}_release.jsonl", "data/castella/clap",
                                         "data/castella/clap_text", train=False, sim_dir=sim), batch_size=100, collate_fn=collate)
    val, _ = predict(m, D("val"), dev)
    test, _ = predict(m, D("test"), dev)
    log = open(f"results/logs/{r}.log").read()
    best_ep = int(re.findall(r"best ep *(\d+)", log)[-1])
    last_ep = int(re.findall(r"^ep *(\d+)", log, re.M)[-1])
    other = [json.load(open(p)) for p in glob.glob(f"results/{v}_s[0-9]/summary.json")]
    summ = dict(variant=v, seed=s, params=sum(p.numel() for p in m.parameters()),
                best=dict(epoch=best_ep, val=val, test=test), train_time_s=None,
                test_infer_s=float(np.mean([o["test_infer_s"] for o in other])) if other else 0.0,
                flags=[f for f in FLAGS if getattr(m.cfg, f)], salvaged=True, last_epoch_logged=last_ep,
                note=f"HPC job was preempted/requeued by the cluster (or stopped at the deadline) after epoch {last_ep} of {80 if v.endswith('_pt') else 200}; best-so-far checkpoint (by val) used")
    json.dump(summ, open(f"results/{r}/summary.json", "w"), indent=1)
    print(r, "best ep", best_ep, "val mAP %.2f | test R1@0.5 %.2f R1@0.7 %.2f mAP %.2f" % (val["mAP"], test["R1@0.5"], test["R1@0.7"], test["mAP"]), flush=True)
