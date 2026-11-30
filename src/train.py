"""Train / evaluate QD-DETR and SG-QD-DETR variants on CASTELLA (CLAP features).

    python src/train.py --variant baseline --seed 1
    python src/train.py --variant full --seed 1
"""
import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data import AMRDataset, collate  # noqa: E402
from losses import Criterion, cxw_to_xx  # noqa: E402
from metrics import evaluate  # noqa: E402
from model import QDDETR  # noqa: E402

# ===== SWITCHES: every change in model.py / losses.py / data.py is turned on by one of these flags =====
FLAGS = ["t2v_null", "t2v_gate", "t2v_conv", "dec_sal_bias", "dec_mass_heads", "sal_score", "sal_detach",
         "clap_prior", "sal_queries", "iou_cls", "aug"]
T2V = ["t2v_null", "t2v_gate", "t2v_conv"]
# ===== VERSIONS: which switches each named model version uses (pick one with --variant) =====
VARIANTS = {
    "baseline": [],
    "t2v": T2V,                                  # (3) internal cross-attention changes only
    "salbias": ["dec_sal_bias"],                 # (1a) saliency -> decoder, static per-head bias
    "mass": ["dec_mass_heads"],                  # (2) saliency-mass conditioned heads
    "score": ["sal_score"],                      # (1b) decoder -> saliency, span saliency-mass scoring
    "mass_score": ["dec_mass_heads", "sal_score"],
    "full": T2V + ["dec_mass_heads", "sal_score"],
    "full_no_t2v_null": ["t2v_gate", "t2v_conv", "dec_mass_heads", "sal_score"],
    "full_detach": T2V + ["dec_mass_heads", "sal_score", "sal_detach"],
    # extension found during testing: zero-shot CLAP similarity as saliency prior / extra input channel
    "baseline_clap": ["clap_prior"],
    "full_clap": T2V + ["dec_mass_heads", "sal_score", "clap_prior"],
    # round 2 (after error analysis): saliency-seeded decoder queries, IoU-aware confidence
    "full_sq": T2V + ["dec_mass_heads", "sal_score", "sal_queries"],
    "full_iou": T2V + ["dec_mass_heads", "sal_score", "iou_cls"],
    "full_sq_iou": T2V + ["dec_mass_heads", "sal_score", "sal_queries", "iou_cls"],
    "baseline_sq": ["sal_queries"],              # control: saliency-seeded queries on plain QD-DETR
    # round 3: training augmentation (distractor splicing + moment-preserving crop)
    "baseline_aug": ["aug"],
    "full_aug": T2V + ["dec_mass_heads", "sal_score", "aug"],
    "full_sq_iou_aug": T2V + ["dec_mass_heads", "sal_score", "sal_queries", "iou_cls", "aug"],
}

# ===== SETTINGS: model size, learning rate, epochs and loss weights shared by all versions =====
BASE = dict(lr=1e-4, wd=1e-4, n_epoch=200, bsz=32, grad_clip=0.1, hidden_dim=256, nheads=8,
            dim_feedforward=1024, enc_layers=2, dec_layers=2, num_queries=10, input_dropout=0.5,
            dropout=0.1, n_sal_queries=5, saliency_margin=0.2, set_cost_span=10, set_cost_giou=1, set_cost_class=4,
            span_loss_coef=10, giou_loss_coef=1, label_loss_coef=4, eos_coef=0.1, lw_saliency=1)


# ===== EVALUATION: run the model on a split, convert guesses to seconds, score with metrics.evaluate =====
@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    preds, gts = {}, {}
    for b in loader:
        out = model(b["aud"].to(dev), b["aud_mask"].to(dev), b["txt"].to(dev), b["txt_mask"].to(dev))
        prob = out["pred_logits"].softmax(-1)[..., 0].cpu()
        spans = cxw_to_xx(out["pred_spans"]).cpu()
        for m, sp, sc in zip(b["meta"], spans, prob):
            dur = m["duration"]
            sp = (sp * dur).clamp(0, dur)
            sp = torch.round(sp)  # round to multiples of clip length (1 s)
            rows = sorted([[float(s), float(e), float(c)] for (s, e), c in zip(sp.tolist(), sc.tolist())],
                          key=lambda x: -x[2])
            preds[m["qid"]] = rows
            gts[m["qid"]] = m["relevant_windows"]
    return evaluate(preds, gts), preds


# ===== MAIN TRAINING SCRIPT =====
def main():
    # --> (1) command-line options (--variant, --seed, --init, --pretrain, ...)
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="baseline", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=BASE["n_epoch"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--data", default="data/castella")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prefix", default="castella", help="annotation file prefix: castella | clotho_moment")
    ap.add_argument("--pretrain", action="store_true", help="pre-training run: no val/test, save last.ckpt")
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning after pre-training)")
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. _pt")
    ap.add_argument("--max_minutes", type=float, default=None, help="stop pre-training after this wall time")
    # --> (2) build the config for the chosen version and fix the random seeds
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = SimpleNamespace(**BASE, **{f: f in VARIANTS[a.variant] for f in FLAGS})
    cfg.n_epoch = a.epochs
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    run = os.path.join(a.out, f"{a.variant}{a.tag}_s{a.seed}")
    os.makedirs(run, exist_ok=True)

    # --> (3) data loaders: train (with augmentation if 'aug' is on), validation and test
    cache = {}
    sim_dir = f"{a.data}/clap_sim" if cfg.clap_prior else None
    clip_len = 1.0
    if a.prefix != "castella":  # other datasets may use a different feature rate: seconds per feature frame
        from data import load_jsonl
        ms = load_jsonl(f"{a.data}/{a.prefix}_train_release.jsonl")[:50]
        clip_len = float(np.median([m["duration"] / len(np.load(f"{a.data}/clap/{m['vid']}.npz")["features"]) for m in ms]))
        print(f"{a.prefix}: {clip_len:.3f} s per feature frame", flush=True)
    D = lambda s, tr: AMRDataset(f"{a.data}/{a.prefix}_{s}_release.jsonl", f"{a.data}/clap", f"{a.data}/clap_text",
                                 train=tr, cache=cache, sim_dir=sim_dir, aug=cfg.aug, clip_len=clip_len)
    tr_l = DataLoader(D("train", True), batch_size=cfg.bsz, shuffle=True, collate_fn=collate, drop_last=False,
                      num_workers=4 if a.pretrain else 0, persistent_workers=a.pretrain)
    if not a.pretrain:
        va_l = DataLoader(D("val", False), batch_size=100, collate_fn=collate)
        te_l = DataLoader(D("test", False), batch_size=100, collate_fn=collate)

    # --> (4) build the model; with --init start from pretrained (Clotho-Moment) weights; AdamW optimizer
    model = QDDETR(cfg).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu"))
        print("initialised from", a.init, flush=True)
    crit = Criterion(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    print(f"[{a.variant} s{a.seed}] params={n_params/1e6:.3f}M flags={[f for f in FLAGS if getattr(cfg, f)]}", flush=True)

    best, best_ep, hist = -1, -1, []
    t0 = time.time()
    # --> (5) TRAINING LOOP: guesses -> loss -> backprop -> update, for every batch
    for ep in range(cfg.n_epoch):
        model.train()
        agg = {}
        for b in tr_l:
            bb = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            bb["spans"] = [s.to(dev) for s in b["spans"]]
            out = model(bb["aud"], bb["aud_mask"], bb["txt"], bb["txt_mask"])
            loss, logs = crit(out, bb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v / len(tr_l)
        # --> (6a) pretraining mode: save last.ckpt every epoch, stop after --max_minutes
        if a.pretrain:
            torch.save(model.state_dict(), os.path.join(run, "last.ckpt"))
            print(f"pt ep{ep:3d} loss={agg['total']:.3f} [{time.time()-t0:.0f}s]", flush=True)
            if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
                break
            continue
        # --> (6b) score on validation; keep the checkpoint with the best validation mAP
        val, _ = predict(model, va_l, dev)
        rec = dict(epoch=ep, train=agg, val=val)
        score = val["mAP"]
        if score > best:
            best, best_ep = score, ep
            test, test_preds = predict(model, te_l, dev)
            rec["test"] = test
            torch.save(model.state_dict(), os.path.join(run, "best.ckpt"))
            with open(os.path.join(run, "test_preds.json"), "w") as f:
                json.dump(test_preds, f)
            best_rec = dict(epoch=ep, val=val, test=test)
        hist.append(rec)
        # --> print progress every 10 epochs
        if ep % 10 == 0 or ep == cfg.n_epoch - 1:
            print(f"ep{ep:3d} loss={agg['total']:.3f} val mAP={val['mAP']:.2f} R1@0.5={val['R1@0.5']:.2f} "
                  f"R1@0.7={val['R1@0.7']:.2f} | best ep{best_ep} test R1@0.5={best_rec['test']['R1@0.5']:.2f} "
                  f"R1@0.7={best_rec['test']['R1@0.7']:.2f} mAP={best_rec['test']['mAP']:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    if a.pretrain:
        print("PRETRAIN_DONE", flush=True)
        return
    # inference latency on the test set (batch 100), averaged over 3 passes after warm-up
    predict(model, te_l, dev)
    ts = []
    for _ in range(3):
        if dev.type == "mps":
            torch.mps.synchronize()
        t1 = time.time()
        with torch.no_grad():
            model.eval()
            for b in te_l:
                model(b["aud"].to(dev), b["aud_mask"].to(dev), b["txt"].to(dev), b["txt_mask"].to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        ts.append(time.time() - t1)
    # --> (7) save summary.json (best epoch, scores, flags) and history.json (every epoch)
    summary = dict(variant=a.variant + a.tag, seed=a.seed, init=a.init, params=n_params, best=best_rec,
                   train_time_s=time.time() - t0, test_infer_s=float(np.median(ts)),
                   flags=[f for f in FLAGS if getattr(cfg, f)])
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(run, "history.json"), "w") as f:
        json.dump(hist, f)
    print("FINAL", json.dumps(summary["best"]["test"]), flush=True)


if __name__ == "__main__":
    main()
