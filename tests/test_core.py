"""Unit / sanity tests.  Run:  .venv/bin/python tests/test_core.py"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from data import AMRDataset, collate, load_jsonl  # noqa: E402
from losses import Criterion, cxw_to_xx, giou_1d, hungarian  # noqa: E402
from metrics import ap_detection, evaluate, iou_cross  # noqa: E402
from model import MHA, QDDETR, mass_features, soft_window  # noqa: E402
from train import BASE, FLAGS, VARIANTS  # noqa: E402

torch.manual_seed(0)
PASSED = []


# ===== TEST RUNNER: each function below is one check; all must pass =====
def test(fn):
    fn()
    PASSED.append(fn.__name__)
    print("PASS", fn.__name__)


def cfg_of(v):
    return SimpleNamespace(**BASE, **{f: f in VARIANTS[v] for f in FLAGS})


# ===== THE 12 CHECKS: metrics, matching, attention, data, every model version, our changes =====
@test
def metrics_oracle_and_iou():
    assert abs(iou_cross([[0, 10]], [[5, 15]])[0, 0] - 5 / 15) < 1e-9
    g = {"a": [[10, 20]], "b": [[0, 5], [30, 40]]}
    r = evaluate({"a": [[10, 20, 1.0]], "b": [[30, 40, 0.9], [0, 5, 0.8]]}, g)
    assert r["R1@0.7"] == 100 and abs(r["mAP"] - 100) < 1e-6
    r = evaluate({"a": [[50, 60, 1.0]], "b": [[50, 60, 1.0]]}, g)
    assert r["R1@0.3"] == 0 and r["mAP"] == 0


@test
def ap_ranking_matters():
    gt = np.array([[0, 10]])
    good = ap_detection(gt, [[0, 10, 0.9], [50, 60, 0.1]])
    bad = ap_detection(gt, [[50, 60, 0.9], [0, 10, 0.1]])
    assert good.mean() == 1.0 and abs(bad.mean() - 0.5) < 1e-9


@test
def giou_and_hungarian():
    a = torch.tensor([[0.0, 0.5]]); b = torch.tensor([[0.0, 0.5], [0.6, 1.0]])
    gi = giou_1d(a, b)
    assert abs(gi[0, 0] - 1) < 1e-6 and gi[0, 1] < 0
    out = dict(pred_spans=torch.tensor([[[0.8, 0.2], [0.25, 0.5]]]), pred_logits=torch.zeros(1, 2, 2))
    (i, j), = hungarian(out, [torch.tensor([[0.25, 0.5]])])
    assert i.tolist() == [1] and j.tolist() == [0]


@test
def mha_matches_torch():
    m = MHA(32, 4, 0.0).eval()
    ref = torch.nn.MultiheadAttention(32, 4, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([m.q.weight, m.k.weight, m.v.weight]))
        ref.in_proj_bias.copy_(torch.cat([m.q.bias, m.k.bias, m.v.bias]))
        ref.out_proj.weight.copy_(m.o.weight); ref.out_proj.bias.copy_(m.o.bias)
    x, y = torch.randn(2, 7, 32), torch.randn(2, 5, 32)
    pad = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
    assert torch.allclose(m(x, y, y, key_pad=pad)[0], ref(x, y, y, key_padding_mask=pad)[0], atol=1e-5)


@test
def soft_window_and_mass():
    ref = torch.tensor([[[0.5, 0.2]]])
    k = soft_window(ref, torch.tensor([100.0]), 100)[0, 0]
    assert k[50] > 0.99 and k[5] < 0.01 and k[95] < 0.01
    p = torch.zeros(1, 100); p[0, 45:55] = 1
    f, _ = mass_features(ref, p, torch.ones(1, 100))
    m_in, m_out, cov, w = f[0, 0].tolist()
    assert 0.4 < m_in < 0.6 and m_out < 0.01 and cov > 0.99 and abs(w - 0.2) < 1e-6


@test
def dataset_targets_roundtrip():
    ds = AMRDataset("data/castella/castella_val_release.jsonl", "data/castella/clap", "data/castella/clap_text", True)
    for i in range(20):
        it = ds[i]
        m = it["meta"]
        xx = (cxw_to_xx(it["spans"]) * m["duration"]).numpy()
        wins = [[min(s, m["duration"]), min(e, m["duration"])] for s, e in m["relevant_windows"]]  # targets clamp to [0,1]
        if len(wins) <= 5:
            assert np.allclose(sorted(xx.tolist()), sorted(wins), atol=1e-3)
        assert it["aud"].shape[1] == 770 and it["sal_all"].sum() > 0


@test
def all_variants_forward_backward_and_shapes():
    ds = AMRDataset("data/castella/castella_val_release.jsonl", "data/castella/clap", "data/castella/clap_text", True,
                    sim_dir="data/castella/clap_sim")
    ds_plain = AMRDataset("data/castella/castella_val_release.jsonl", "data/castella/clap", "data/castella/clap_text", True)
    for v in VARIANTS:
        cfg = cfg_of(v)
        b = collate([(ds if cfg.clap_prior else ds_plain)[i] for i in range(3)])
        m = QDDETR(cfg)
        out = m(b["aud"], b["aud_mask"], b["txt"], b["txt_mask"])
        nq = 10 + (cfg.n_sal_queries if cfg.sal_queries else 0)  # saliency-seeded queries are extra
        assert out["pred_spans"].shape == (3, nq, 2) and out["pred_logits"].shape == (3, nq, 2)
        assert out["saliency"].shape == b["aud_mask"].shape and len(out["aux"]) == 1
        loss, _ = Criterion(cfg)(out, b)
        loss.backward()
        assert torch.isfinite(loss)


@test
def saliency_scoring_is_identity_at_init():
    """score_fuse is zero-initialised, so 'score' must equal baseline when weights are shared."""
    torch.manual_seed(1)
    base = QDDETR(cfg_of("baseline")).eval()
    sc = QDDETR(cfg_of("score")).eval()
    sd = {k: v for k, v in sc.state_dict().items() if not k.startswith("score_fuse")}
    base.load_state_dict(sd)
    ds = AMRDataset("data/castella/castella_val_release.jsonl", "data/castella/clap", "data/castella/clap_text", False)
    b = collate([ds[i] for i in range(2)])
    with torch.no_grad():
        o1 = base(b["aud"], b["aud_mask"], b["txt"], b["txt_mask"])
        o2 = sc(b["aud"], b["aud_mask"], b["txt"], b["txt_mask"])
    assert torch.allclose(o1["pred_logits"], o2["pred_logits"], atol=1e-6)


@test
def t2v_null_mass_is_a_probability():
    from model import T2VLayer
    cfg = cfg_of("t2v")
    l = T2VLayer(32, 4, 64, 0.0, cfg).eval()
    a, t = torch.randn(2, 9, 32), torch.randn(2, 4, 32)
    _, rel = l(a, torch.zeros_like(a), torch.ones(2, 9), t, torch.ones(2, 4))
    assert rel.shape == (2, 9) and (rel >= 0).all() and (rel <= 1).all()


@test
def splits_disjoint():
    vids = {s: {m["vid"] for m in load_jsonl(f"data/castella/castella_{s}_release.jsonl")} for s in ("train", "val", "test")}
    assert not (vids["train"] & vids["test"]) and not (vids["train"] & vids["val"]) and not (vids["val"] & vids["test"])



@test
def augmentation_keeps_moments_and_targets():
    import random
    random.seed(1)
    ds = AMRDataset("data/castella/castella_train_release.jsonl", "data/castella/clap", "data/castella/clap_text", True, aug=True)
    for i in range(60):
        m, orig = ds.data[i], ds._aud(ds.data[i]["vid"])
        it = ds[i]
        L = it["aud"].shape[0]
        xx = cxw_to_xx(it["spans"]) * L
        assert (xx[:, 0] >= -1e-4).all() and (xx[:, 1] <= L + 1e-4).all() and it["sal_all"].sum() > 0
        if L == len(orig):  # not cropped: the true moments must be untouched by splicing
            for s_, e_ in m["relevant_windows"]:
                a_, b_ = int(np.floor(s_)), int(min(np.ceil(e_), L))
                assert np.allclose(it["aud"][a_:b_, :768].numpy(), orig[a_:b_])


@test
def saliency_anchors_find_the_bump():
    from model import saliency_anchors
    sal = torch.full((1, 100), -4.0)
    sal[0, 40:50] = 4.0  # one clear bump at clips 40..49
    anc = saliency_anchors(sal, torch.ones(1, 100), K=3)
    cx, w = anc[0, 0].tolist()
    assert abs(cx - 0.45) < 0.03 and abs(w - 0.10) < 0.04, (cx, w)
    assert anc.shape == (1, 3, 2) and (anc >= 0).all() and (anc <= 1).all()

print(f"\n{len(PASSED)} tests passed")
