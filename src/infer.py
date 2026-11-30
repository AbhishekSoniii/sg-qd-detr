"""End-to-end inference on raw audio: MS-CLAP 2023 features (same recipe as CASTELLA/Lighthouse:
44.1 kHz, 1 s windows, 1 s hop, HTSAT 768-d embeddings; token-level text features) -> QD-DETR / SG-QD-DETR."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import l2n  # noqa: E402
from losses import cxw_to_xx  # noqa: E402
from model import QDDETR  # noqa: E402
from train import BASE, FLAGS, VARIANTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLAP = None


# ===== CLAP MODEL: load MS-CLAP 2023 once (turns audio / text into vectors) =====
def clap():
    global _CLAP
    if _CLAP is None:
        os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".tools", "hf"))
        from msclap import CLAP
        _CLAP = CLAP(version="2023", use_cuda=False)
        _CLAP.clap.eval()
    return _CLAP


# ===== read an audio file (or array) as mono, resampled for CLAP =====
def load_audio(path_or_array, sr=None):
    import soundfile as sf
    import torchaudio.functional as AF
    if isinstance(path_or_array, str):
        x, sr = sf.read(path_or_array, dtype="float32", always_2d=True)
        x = x.mean(1)
    else:
        x = np.asarray(path_or_array, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(1)
        if np.abs(x).max() > 1.5:  # int PCM from gradio
            x = x / 32768.0
    t = torch.from_numpy(x)
    if sr != 44100:
        t = AF.resample(t, sr, 44100)
    return t


# ===== RAW AUDIO -> 1 CLAP vector per second =====
@torch.no_grad()
def audio_features(path_or_array, sr=None, max_sec=300, batch=64):
    w = load_audio(path_or_array, sr)[: max_sec * 44100]
    n = int(len(w) // 44100)
    clips = w[: n * 44100].unfold(0, 44100, 44100)
    enc = clap().clap.audio_encoder.base
    embs = [enc(clips[i:i + batch])["embedding"] for i in range(0, n, batch)]
    return torch.cat(embs).numpy(), n


# ===== QUESTION -> 1 CLAP vector per word =====
@torch.no_grad()
def text_features(query):
    c = clap()
    pre = c.preprocess_text([query])
    x = c.clap.caption_encoder.base(**pre)[0][0]
    n = int(pre["attention_mask"][0].sum())
    return x[:n].numpy()


# ===== LOAD A TRAINED MODEL: rebuild the version's config and load its best.ckpt =====
def load_model(variant, seed=None, results="results", device="cpu"):
    """Load best checkpoint of a variant (seed=None -> seed with best val mAP)."""
    if seed is None:
        best, seed = -1, None
        for s in (1, 2, 3):
            p = os.path.join(ROOT, results, f"{variant}_s{s}", "summary.json")
            if os.path.exists(p):
                v = json.load(open(p))["best"]["val"]["mAP"]
                if v > best:
                    best, seed = v, s
        if seed is None:  # runs still training: use any saved best checkpoint
            seed = next(s for s in (1, 2, 3) if os.path.exists(os.path.join(ROOT, results, f"{variant}_s{s}", "best.ckpt")))
    base = variant[:-3] if variant.endswith("_pt") else variant  # "_pt" = fine-tuned after Clotho-Moment pre-training
    cfg = SimpleNamespace(**BASE, **{f: f in VARIANTS[base] for f in FLAGS})
    m = QDDETR(cfg)
    sd = torch.load(os.path.join(ROOT, results, f"{variant}_s{seed}", "best.ckpt"), map_location="cpu")
    m.load_state_dict(sd)
    return m.to(device).eval(), seed


# ===== zero-shot similarity between each second and the question (no training) =====
@torch.no_grad()
def clap_similarity(aud_feat, txt_feat):
    """Zero-shot CLAP joint-space cosine similarity per 1 s window (raw, not normalised)."""
    c = clap().clap
    a = torch.nn.functional.normalize(c.audio_encoder.projection(torch.from_numpy(aud_feat.astype(np.float32))), dim=-1)
    q = torch.nn.functional.normalize(c.caption_encoder.projection(torch.from_numpy(txt_feat[-1:].astype(np.float32))), dim=-1)
    return (a @ q[0]).numpy()


# ===== RUN A MODEL on one recording + question -> top answers in seconds + saliency curve =====
@torch.no_grad()
def predict(model, aud_feat, txt_feat, duration=None, topk=5):
    a = torch.from_numpy(l2n(aud_feat.astype(np.float32)))
    L = a.shape[0]
    tef_st = torch.arange(0, L, 1.0) / L
    a = torch.cat([a, torch.stack([tef_st, tef_st + 1.0 / L], 1)], 1)
    if model.clap_prior:
        s = clap_similarity(aud_feat, txt_feat)
        a = torch.cat([a, torch.from_numpy(((s - s.mean()) / (s.std() + 1e-6)).astype(np.float32))[:, None]], 1)
    a = a[None]
    t = torch.from_numpy(l2n(txt_feat.astype(np.float32)[:32]))[None]
    dev = next(model.parameters()).device
    out = model(a.to(dev), torch.ones(1, L, device=dev), t.to(dev), torch.ones(1, t.shape[1], device=dev))
    dur = duration or L
    prob = out["pred_logits"][0].softmax(-1)[:, 0].cpu()
    sp = torch.round((cxw_to_xx(out["pred_spans"][0]).cpu() * dur).clamp(0, dur))
    rows = sorted([[float(s), float(e), float(c)] for (s, e), c in zip(sp.tolist(), prob.tolist())], key=lambda r: -r[2])
    sal = torch.sigmoid(out["saliency"][0]).cpu().numpy()
    return rows[:topk], sal
