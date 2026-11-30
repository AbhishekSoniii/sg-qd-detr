"""CASTELLA audio-moment-retrieval dataset (Lighthouse/QVHighlights jsonl format, CLAP features)."""
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset


# ===== SMALL HELPERS: read annotation files, normalise vectors, convert (start, end) -> (centre, width) =====
def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def l2n(x, eps=1e-5):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def span_xx_to_cxw(x):
    return torch.stack([(x[..., 0] + x[..., 1]) / 2, x[..., 1] - x[..., 0]], dim=-1)


# ===== DATASET: one example = audio features + question features + targets (true moments, saliency labels) =====
class AMRDataset(Dataset):
    def __init__(self, jsonl, aud_dir, txt_dir, train=True, max_l=300, max_q=32,
                 max_windows=5, clip_len=1.0, cache=None, sim_dir=None, aug=False):
        self.data = load_jsonl(jsonl)
        self.aug = aug and train and not sim_dir  # (the CLAP-prior channel cannot be spliced, so no aug there)
        self.sim_dir = sim_dir  # optional CLAP joint-space similarity prior (z-normalised), one extra channel
        self.aud_dir, self.txt_dir = aud_dir, txt_dir
        self.train, self.max_l, self.max_q = train, max_l, max_q
        self.max_windows, self.clip_len = max_windows, clip_len
        self.cache = {} if cache is None else cache  # vid -> np.float16 features

    def __len__(self):
        return len(self.data)

    # ===== load the CLAP audio vectors (1 per second) of a recording, normalised and cached =====
    def _aud(self, vid):
        if vid not in self.cache:
            f = np.load(os.path.join(self.aud_dir, f"{vid}.npz"))["features"][: self.max_l]
            self.cache[vid] = l2n(f.astype(np.float32)).astype(np.float16)
        return self.cache[vid].astype(np.float32)

    # ===== load the CLAP word vectors of a question =====
    def _txt(self, qid):
        f = np.load(os.path.join(self.txt_dir, f"qid{qid}.npz"))["last_hidden_state"][: self.max_q]
        return l2n(f.astype(np.float32))

    # ===== CHANGE (6) DISTRACTOR SPLICING: swap background around true moments with other recordings + random crops (training only) =====
    def augment(self, a, wins):
        """Distractor splicing + moment-preserving crop (training only).
        (1) p=0.5: every stretch OUTSIDE the true moments is, with p=0.5, overwritten by audio from another random
            recording -> new background sounds around the same moments, so the model must match the query, not memorise
            the recording.  (2) p=0.5: random crop that keeps every true moment, so moments appear at new positions/scales."""
        L = len(a)
        if random.random() < 0.5:
            other = self._aud(self.data[random.randrange(len(self.data))]["vid"])
            inside = np.zeros(L, bool)
            for s, e in wins:
                inside[int(np.floor(s)): int(np.ceil(e))] = True
            a = a.copy()
            i = 0
            while i < L:
                if inside[i]:
                    i += 1
                    continue
                j = i
                while j < L and not inside[j]:
                    j += 1
                if random.random() < 0.5 and len(other) > 0:
                    n = j - i
                    st = random.randrange(max(1, len(other) - n + 1))
                    seg = other[st: st + n]
                    if len(seg) < n:
                        seg = np.resize(seg, (n, other.shape[1]))
                    a[i:j] = seg
                i = j
        if random.random() < 0.5 and wins:
            lo = min(s for s, _ in wins)
            hi = max(e for _, e in wins)
            a0 = random.randint(0, max(0, int(np.floor(lo))))
            b0 = random.randint(min(L, int(np.ceil(hi))), L)
            if b0 - a0 >= max(10, L // 2):
                a = a[a0:b0]
                wins = [[s - a0, e - a0] for s, e in wins]
        return a, wins

    # ===== BUILD ONE EXAMPLE =====
    def __getitem__(self, i):
        m = self.data[i]
        a_np = self._aud(m["vid"])
        wins_all = [[float(s), float(min(e, len(a_np) * self.clip_len))] for s, e in m["relevant_windows"]]
        # --> apply the augmentation (change 6) if switched on
        if self.aug:
            a_np, wins_all = self.augment(a_np, wins_all)
        aud = torch.from_numpy(np.ascontiguousarray(a_np))
        L = aud.shape[0]
        # --> add 2 numbers per second for its position in time (768 -> 770)
        tef_st = torch.arange(0, L, 1.0) / L
        aud = torch.cat([aud, torch.stack([tef_st, tef_st + 1.0 / L], 1)], 1)  # audio_tef (768+2)
        # --> optional CLAP-similarity input channel (only the '+ CLAP prior' versions)
        if self.sim_dir:
            z = torch.from_numpy(np.load(os.path.join(self.sim_dir, f"{m['qid']}.npy"))[:L])
            aud = torch.cat([aud, z[:, None]], 1)  # (768+2+1)
        item = dict(meta=m, aud=aud, txt=torch.from_numpy(self._txt(m["qid"])))
        # --> training targets: true moments as (centre, width) fractions + saliency labels (1 inside a moment)
        if self.train:
            wins = list(wins_all)
            if len(wins) > self.max_windows:
                random.shuffle(wins)
                wins = wins[: self.max_windows]
            w = torch.tensor(wins, dtype=torch.float32) / (L * self.clip_len)
            item["spans"] = span_xx_to_cxw(w.clamp(0, 1))
            # saliency: clips inside ANY relevant window are positive (binary, no graded scores in AMR)
            lab = np.zeros(L, dtype=np.float32)
            for s, e in wins_all:
                st = int(s / self.clip_len)
                ed = max(0, min(int(e / self.clip_len), L) - 1)
                lab[min(st, ed): ed + 1] = 1
            pos = np.where(lab > 0)[0].tolist()
            neg = np.where(lab == 0)[0].tolist()
            if len(pos) == 0:
                pos = [0]
            p = random.sample(pos, 2) if len(pos) >= 2 else pos * 2
            n = random.sample(neg, 2) if len(neg) >= 2 else p
            item.update(sal_all=torch.from_numpy(lab), sal_pos=torch.tensor(p), sal_neg=torch.tensor(n))
        return item


# ===== BATCHING: pad examples to the same length and mark the padding with masks =====
def _pad(seqs):
    L = max(s.shape[0] for s in seqs)
    out = seqs[0].new_zeros((len(seqs), L) + tuple(seqs[0].shape[1:]))
    mask = torch.zeros(len(seqs), L)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
        mask[i, : s.shape[0]] = 1
    return out, mask


def collate(batch):
    aud, aud_mask = _pad([b["aud"] for b in batch])
    txt, txt_mask = _pad([b["txt"] for b in batch])
    out = dict(meta=[b["meta"] for b in batch], aud=aud, aud_mask=aud_mask, txt=txt, txt_mask=txt_mask)
    if "spans" in batch[0]:
        out["spans"] = [b["spans"] for b in batch]
        out["sal_all"], _ = _pad([b["sal_all"] for b in batch])
        out["sal_pos"] = torch.stack([b["sal_pos"] for b in batch])
        out["sal_neg"] = torch.stack([b["sal_neg"] for b in batch])
    return out
