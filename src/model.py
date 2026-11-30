"""QD-DETR (Moon et al., CVPR 2023) re-implemented batch-first for audio moment retrieval,
plus the proposed Saliency-Guided extensions (SG-QD-DETR).

Baseline path mirrors Lighthouse's qd_detr.py / qd_detr_transformer.py (same layers, init, losses).
Every proposed change is behind a flag in `cfg` so ablations switch them on one at a time:

  cfg.t2v_null   : learnable "null" text token in the text-to-audio cross-attention
  cfg.t2v_gate   : query-relevance gate on the cross-attention residual
  cfg.t2v_conv   : depthwise temporal conv inside the cross-attention FFN
  cfg.dec_sal_bias : saliency -> decoder: per-head log-saliency bias in decoder cross-attention
  cfg.dec_mass_heads: per-query, per-head attention strength + head gates predicted from the
                     *saliency mass* inside each query's current anchor span
  cfg.sal_score  : decoder -> saliency: each query's confidence is corrected by the saliency mass
                     of its predicted span (gradient flows back into the saliency head)
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


# ===== SMALL HELPERS: math utilities and tiny networks used by every part of the model =====
def inverse_sigmoid(x, eps=1e-3):
    x = x.clamp(0, 1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__()
        dims = [i] + [h] * (n - 1)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:] + [o]))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = F.relu(l(x)) if k < len(self.layers) - 1 else l(x)
        return x


class LinearLayer(nn.Module):
    def __init__(self, i, o, dropout, relu):
        super().__init__()
        self.ln, self.drop, self.lin, self.relu = nn.LayerNorm(i), nn.Dropout(dropout), nn.Linear(i, o), relu

    def forward(self, x):
        x = self.lin(self.drop(self.ln(x)))
        return F.relu(x) if self.relu else x


# ===== POSITION ENCODING: tells the model where each second / each guess sits in time =====
def sine_pos(mask, d, temperature=10000):
    """PositionEmbeddingSine(normalize=True) from Moment-DETR. mask: (B,L) 1=valid."""
    x = mask.cumsum(1)
    x = x / (x[:, -1:] + 1e-6) * 2 * math.pi
    dim_t = torch.arange(d, dtype=torch.float32, device=mask.device)
    dim_t = temperature ** (2 * (dim_t // 2) / d)
    p = x[:, :, None] / dim_t
    return torch.stack((p[:, :, 0::2].sin(), p[:, :, 1::2].cos()), dim=3).flatten(2)


def gen_sineembed_for_position(pos):  # (B,Nq,2) -> (B,Nq,256)
    dim_t = torch.arange(128, dtype=torch.float32, device=pos.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / 128)
    out = []
    for k in range(2):
        p = pos[:, :, k, None] * 2 * math.pi / dim_t
        out.append(torch.stack((p[:, :, 0::2].sin(), p[:, :, 1::2].cos()), dim=3).flatten(2))
    return torch.cat(out, 2)


# ===== ATTENTION CORE: multi-head attention with an optional extra bias (used to inject saliency) =====
def attn_core(q, k, v, h, key_pad=None, bias=None, drop=None):
    """q:(B,Nq,Dq) k:(B,Nk,Dq) v:(B,Nk,Dv); key_pad True=pad; bias broadcastable to (B,h,Nq,Nk).
    Returns per-head outputs (B,h,Nq,Dv/h) and weights (B,h,Nq,Nk)."""
    B, Nq, Dq = q.shape
    Nk, Dv = k.shape[1], v.shape[2]
    q = q.view(B, Nq, h, Dq // h).transpose(1, 2)
    k = k.view(B, Nk, h, Dq // h).transpose(1, 2)
    v = v.view(B, Nk, h, Dv // h).transpose(1, 2)
    logits = q @ k.transpose(-1, -2) / math.sqrt(Dq // h)
    if bias is not None:
        logits = logits + bias
    if key_pad is not None:
        logits = logits.masked_fill(key_pad[:, None, None, :], -1e9)
    w = logits.softmax(-1)
    if drop is not None:
        w = drop(w)
    return w @ v, w


def merge_heads(o):  # (B,h,N,dh) -> (B,N,h*dh)
    B, h, N, dh = o.shape
    return o.transpose(1, 2).reshape(B, N, h * dh)


class MHA(nn.Module):
    """Standard multi-head attention (== nn.MultiheadAttention) that also returns weights."""

    def __init__(self, d, h, dropout):
        super().__init__()
        self.h = h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, key_pad=None, bias=None):
        o, w = attn_core(self.q(q), self.k(k), self.v(v), self.h, key_pad, bias, self.drop)
        return self.o(merge_heads(o)), w


# ----------------------------------------------------------------------------- encoder
# ===== STEP 1 - TEXT->AUDIO CROSS-ATTENTION: every second reads the question words (QD-DETR). Change (3): null token, gate, time-conv =====
class T2VLayer(nn.Module):
    """Query-dependent text->audio cross-attention layer (QD-DETR's T2V encoder layer)
    with optional internal changes: null token, relevance gate, temporal conv FFN."""

    def __init__(self, d, h, ff, dropout, cfg):
        super().__init__()
        self.cfg = cfg
        self.attn = MHA(d, h, dropout)
        self.lin1, self.lin2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        if cfg.t2v_null:
            self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        if cfg.t2v_gate:
            self.gate = nn.Linear(2 * d, d)
        if cfg.t2v_conv:
            self.dwconv = nn.Conv1d(ff, ff, 3, padding=1, groups=ff)

    def forward(self, a, a_pos, a_mask, t, t_mask):
        """a:(B,L,d) audio, t:(B,Lq,d) text, masks 1=valid. Returns new audio + relevance mass (B,L)."""
        t_pad = t_mask == 0
        # --> (3a) add the 'nothing relevant' token as an extra word the audio can attend to
        if self.cfg.t2v_null:
            t = torch.cat([self.null.expand(t.shape[0], -1, -1), t], 1)
            t_pad = torch.cat([t_pad.new_zeros(t.shape[0], 1), t_pad], 1)
        # --> each second attends to the question words
        out, w = self.attn(a + a_pos, t, t, key_pad=t_pad)
        rel = (1 - w[..., 0].mean(1)) if self.cfg.t2v_null else None  # mass NOT on null token
        # --> (3b) gate: decide how much of the attention output to keep
        if self.cfg.t2v_gate:
            out = torch.sigmoid(self.gate(torch.cat([a, out], -1))) * out
        a = self.n1(a + self.d1(out))
        hdn = self.lin1(a)
        # --> (3c) time-conv: each second also mixes with its neighbours
        if self.cfg.t2v_conv:
            hm = hdn * a_mask[..., None]
            hdn = hdn + self.dwconv(hm.transpose(1, 2)).transpose(1, 2)
        a = self.n2(a + self.d2(self.lin2(self.d0(F.relu(hdn)))))
        return a, rel


# ===== STEP 2 - ENCODER LAYER: the seconds attend to each other for context =====
class EncLayer(nn.Module):
    def __init__(self, d, h, ff, dropout):
        super().__init__()
        self.attn = MHA(d, h, dropout)
        self.lin1, self.lin2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, pos, pad):
        o, _ = self.attn(x + pos, x + pos, x, key_pad=pad)
        x = self.n1(x + self.d1(o))
        return self.n2(x + self.d2(self.lin2(self.d0(F.relu(self.lin1(x))))))


# ----------------------------------------------------------------------------- saliency mass
# ===== CHANGE (2) SALIENCY MASS: soft 'inside this guess' mask for every guess =====
def soft_window(ref, L_valid, L, tau_clips=1.0):
    """ref:(B,Nq,2) normalised (center,width); L_valid:(B,) -> soft membership k:(B,Nq,L) in [0,1]."""
    t = torch.arange(L, device=ref.device, dtype=ref.dtype)[None, None, :]
    Lv = L_valid[:, None, None]
    u = (t + 0.5) / Lv
    st, ed = ref[..., 0:1] - ref[..., 1:2] / 2, ref[..., 0:1] + ref[..., 1:2] / 2
    tau = tau_clips / Lv
    k = torch.sigmoid((u - st) / tau) * torch.sigmoid((ed - u) / tau)
    return k * (t < Lv).to(ref.dtype)


# ===== CHANGE (2) SALIENCY MASS FEATURES: saliency inside vs outside each guess -> 4 numbers per guess =====
def mass_features(ref, p, a_mask):
    """Saliency-mass statistics of each query span. p:(B,L) saliency probs (0 at padding).
    Returns feats (B,Nq,4) = [mean sal inside, mean sal outside, coverage of total mass, width], and k."""
    L_valid = a_mask.sum(1)
    k = soft_window(ref, L_valid, a_mask.shape[1])
    p_ = (p * a_mask)[:, None, :]
    inside = (p_ * k).sum(-1)
    m_in = inside / (k.sum(-1) + 1e-4)
    m_out = (p_ * (1 - k) * a_mask[:, None]).sum(-1) / (((1 - k) * a_mask[:, None]).sum(-1) + 1e-4)
    cov = inside / (p_.sum(-1) + 1e-4)
    return torch.stack([m_in, m_out, cov, ref[..., 1]], -1), k


# ----------------------------------------------------------------------------- decoder
# ===== STEP 4 - DECODER LAYER: guessers compare notes, listen to the audio, and (ours) follow saliency =====
class DecLayer(nn.Module):
    """DAB/Conditional-DETR style decoder layer used by QD-DETR, + saliency-guided cross-attention."""

    def __init__(self, d, h, ff, dropout, cfg, first):
        super().__init__()
        self.h, self.d, self.cfg = h, d, cfg
        self.sa_qc, self.sa_qp, self.sa_kc, self.sa_kp, self.sa_v = (nn.Linear(d, d) for _ in range(5))
        self.sa_out = nn.Linear(d, d)
        self.ca_qc, self.ca_kc, self.ca_kp, self.ca_v, self.ca_qsine = (nn.Linear(d, d) for _ in range(5))
        self.ca_qp = nn.Linear(d, d) if first else None  # keep_query_pos=False
        self.ca_out = nn.Linear(d, d)
        self.lin1, self.lin2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2, self.d3 = (nn.Dropout(dropout) for _ in range(4))
        self.adrop1, self.adrop2 = nn.Dropout(dropout), nn.Dropout(dropout)
        if cfg.dec_mass_heads:
            # saliency-mass features -> per-head [alpha (sal bias), gamma (span prior), gate]
            self.mass_mlp = MLP(4, 64, 3 * h, 2)
        elif cfg.dec_sal_bias:
            self.alpha_raw = nn.Parameter(torch.zeros(h))

    # ===== start the saliency controls at a gentle, neutral setting so training is stable =====
    def sg_init(self):
        sp = math.log(math.e ** 0.1 - 1)  # softplus^-1(0.1)
        if self.cfg.dec_mass_heads:
            last = self.mass_mlp.layers[-1]
            nn.init.zeros_(last.weight)
            last.bias.data[: 2 * self.h] = sp
            last.bias.data[2 * self.h:] = 0.0  # gate = 2*sigmoid(0) = 1
        elif self.cfg.dec_sal_bias:
            self.alpha_raw.data.fill_(sp)

    def forward(self, tgt, mem, mem_pad, pos, qpos, qsine, ref, sal, a_mask):
        B, Nq, d = tgt.shape
        L = mem.shape[1]
        # self-attention
        # --> (a) guessers compare notes (self-attention)
        q = self.sa_qc(tgt) + self.sa_qp(qpos)
        k = self.sa_kc(tgt) + self.sa_kp(qpos)
        o, _ = attn_core(q, k, self.sa_v(tgt), self.h, drop=self.adrop1)
        tgt = self.n1(tgt + self.d1(self.sa_out(merge_heads(o))))
        # cross-attention (content + positional parts concatenated per head)
        # --> (b) build the cross-attention query/key from content + position of each guess
        qc, kc, v, kp = self.ca_qc(tgt), self.ca_kc(mem), self.ca_v(mem), self.ca_kp(pos)
        if self.ca_qp is not None:
            qc, kc = qc + self.ca_qp(qpos), kc + kp
        hd = d // self.h
        q = torch.cat([qc.view(B, Nq, self.h, hd), self.ca_qsine(qsine).view(B, Nq, self.h, hd)], 3).view(B, Nq, 2 * d)
        k = torch.cat([kc.view(B, L, self.h, hd), kp.view(B, L, self.h, hd)], 3).view(B, L, 2 * d)

        # --> (c) OURS - saliency-guided attention: (1a) bias toward high-saliency seconds; (2) per-head strength / focus / gate from the saliency mass of each guess
        bias, gate = None, None
        if sal is not None and (self.cfg.dec_mass_heads or self.cfg.dec_sal_bias):
            s = sal.detach() if self.cfg.sal_detach else sal
            logp = F.logsigmoid(s)[:, None, None, :]  # (B,1,1,L)
            if self.cfg.dec_mass_heads:
                feats, kwin = mass_features(ref, torch.sigmoid(s), a_mask)
                a = self.mass_mlp(feats)  # (B,Nq,3h)
                alpha = F.softplus(a[..., : self.h]).transpose(1, 2)[..., None]  # (B,h,Nq,1)
                gamma = F.softplus(a[..., self.h: 2 * self.h]).transpose(1, 2)[..., None]
                gate = (2 * torch.sigmoid(a[..., 2 * self.h:])).transpose(1, 2)[..., None]  # (B,h,Nq,1)
                bias = alpha * logp + gamma * torch.log(kwin + 1e-4)[:, None]
            else:
                bias = F.softplus(self.alpha_raw)[None, :, None, None] * logp
        # --> (d) listen to the audio with that bias, then the feed-forward block
        o, _ = attn_core(q, k, v, self.h, key_pad=mem_pad, bias=bias, drop=self.adrop2)
        if gate is not None:
            o = o * gate
        tgt = self.n2(tgt + self.d2(self.ca_out(merge_heads(o))))
        return self.n3(tgt + self.d3(self.lin2(self.d0(F.relu(self.lin1(tgt))))))


# ===== STEP 4 - DECODER (2 layers): every layer refines each guess's (centre, width) =====
class Decoder(nn.Module):
    def __init__(self, d, h, ff, dropout, n, cfg):
        super().__init__()
        self.layers = nn.ModuleList(DecLayer(d, h, ff, dropout, cfg, i == 0) for i in range(n))
        self.norm = nn.LayerNorm(d)
        self.query_scale = MLP(d, d, d, 2)
        self.ref_point_head = MLP(d, d, d, 2)
        self.bbox_embed = MLP(d, d, 2, 3)
        self.ref_anchor_head = MLP(d, d, 1, 2)

    def forward(self, mem, mem_pad, pos, refpoints_unsig, sal, a_mask):
        B = mem.shape[0]
        ref = refpoints_unsig.sigmoid()
        ref = ref[None].expand(B, -1, -1) if ref.dim() == 2 else ref
        refs, inter = [ref], []
        out = mem.new_zeros(B, ref.shape[1], mem.shape[2])
        # --> per layer: turn the current guess into a position signal, run the layer, nudge the guess
        for i, layer in enumerate(self.layers):
            sine = gen_sineembed_for_position(ref)
            qpos = self.ref_point_head(sine)
            if i > 0:
                sine = sine * self.query_scale(out)
            sine = sine * (self.ref_anchor_head(out).sigmoid()[..., 0] / ref[..., 1]).unsqueeze(-1)
            out = layer(out, mem, mem_pad, pos, qpos, sine, ref, sal, a_mask)
            new = (self.bbox_embed(out) + inverse_sigmoid(ref)).sigmoid()
            if i != len(self.layers) - 1:
                refs.append(new)
            ref = new.detach()
            inter.append(self.norm(out))
        return torch.stack(inter), torch.stack(refs)


# ===== STEP 3 - CHANGE (4) SALIENCY-SEEDED QUERIES (our main idea): the 5 strongest saliency bumps become 5 starting guesses =====
@torch.no_grad()
def saliency_anchors(sal, a_mask, K=5, pad=2):
    """Saliency-seeded queries: the K strongest saliency bumps -> (B,K,2) anchors (cx, w), normalised by L.
    Each bump = contiguous run around a peak where p >= (p_peak + mean p) / 2; picked greedily with suppression."""
    B, L = sal.shape
    m = a_mask > 0
    p = torch.sigmoid(sal).masked_fill(~m, 0)
    p = F.avg_pool1d(p[:, None], 3, 1, 1)[:, 0].masked_fill(~m, 0)  # light smoothing
    Lv = m.sum(1).clamp(min=1).float()
    mean = p.sum(1) / Lv
    idx = torch.arange(L, device=sal.device)[None].expand(B, -1)
    work = p.masked_fill(~m, -1.0)
    out = []
    # --> repeat K=5 times: highest peak -> grow while above (peak+mean)/2 -> save (centre, width) -> block it
    for _ in range(K):
        v, pk = work.max(1)  # (B,)
        thr = (v + mean) / 2
        below = (p < thr[:, None]) | ~m
        left = torch.where(below & (idx < pk[:, None]), idx, torch.full_like(idx, -1)).max(1)[0] + 1
        right = torch.where(below & (idx > pk[:, None]), idx, torch.full_like(idx, L)).min(1)[0]
        right = torch.minimum(right.float(), Lv)
        left = left.float()
        cx, w = (left + right) / 2 / Lv, ((right - left) / Lv).clamp(min=1 / Lv)
        out.append(torch.stack([cx.clamp(0, 1), w.clamp(max=1)], -1))
        sup = (idx >= (left[:, None] - pad)) & (idx < (right[:, None] + pad))
        work = work.masked_fill(sup, -1.0)
    return torch.stack(out, 1)


# ----------------------------------------------------------------------------- full model
# ===== FULL MODEL: puts all steps together; every change is switched on/off by cfg flags (see train.py FLAGS) =====
class QDDETR(nn.Module):
    def __init__(self, cfg, aud_dim=770, txt_dim=768):
        super().__init__()
        self.cfg = cfg
        self.clap_prior = getattr(cfg, "clap_prior", False)
        aud_dim += int(self.clap_prior)
        d, h, ff, dr = cfg.hidden_dim, cfg.nheads, cfg.dim_feedforward, cfg.dropout
        self.d = d
        self.txt_proj = nn.Sequential(LinearLayer(txt_dim, d, cfg.input_dropout, True),
                                      LinearLayer(d, d, cfg.input_dropout, False))
        self.aud_proj = nn.Sequential(LinearLayer(aud_dim, d, cfg.input_dropout, True),
                                      LinearLayer(d, d, cfg.input_dropout, False))
        self.t2v = nn.ModuleList(T2VLayer(d, h, ff, dr, cfg) for _ in range(cfg.enc_layers))
        self.enc = nn.ModuleList(EncLayer(d, h, ff, dr) for _ in range(cfg.enc_layers))
        self.dec = Decoder(d, h, ff, dr, cfg.dec_layers, cfg)
        for m in (self.t2v, self.enc, self.dec):  # Transformer._reset_parameters
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        for l in self.dec.layers:
            l.sg_init()
        # --> the 10 learned starting guesses + output heads (confidence, start/end)
        self.query_embed = nn.Embedding(cfg.num_queries, 2)
        self.class_embed = nn.Linear(d, 2)  # 0 = foreground, 1 = background
        self.span_embed = MLP(d, d, 2, 3)
        # --> saliency head: score per second = audio vector x global summary of the recording
        self.sal_p1, self.sal_p2 = nn.Linear(d, d), nn.Linear(d, d)
        self.global_tok = nn.Parameter(torch.randn(d))
        self.global_pos = nn.Parameter(torch.randn(d))
        if cfg.t2v_null:
            self.rel_w = nn.Parameter(torch.zeros(1))  # weight of cross-attn relevance mass prior on saliency
        if self.clap_prior:
            self.clap_w = nn.Parameter(torch.tensor(0.5))  # weight of CLAP zero-shot similarity in saliency
        # --> CHANGE (1b): tiny network that corrects each guess's confidence by its saliency mass
        if cfg.sal_score:
            self.score_fuse = MLP(4, 64, 1, 2)
            nn.init.zeros_(self.score_fuse.layers[-1].weight)
            nn.init.zeros_(self.score_fuse.layers[-1].bias)

    # ===== ENCODE: cross-attention + encoder + saliency score per second =====
    def encode(self, a, a_mask, t, t_mask, a_pos):
        rel = None
        for l in self.t2v:
            a, rel = l(a, a_pos, a_mask, t, t_mask)
        B = a.shape[0]
        x = torch.cat([self.global_tok.expand(B, 1, -1), a], 1)
        pos = torch.cat([self.global_pos.expand(B, 1, -1), a_pos], 1)
        pad = torch.cat([a_mask.new_ones(B, 1), a_mask], 1) == 0
        for l in self.enc:
            x = l(x, pos, pad)
        g, mem = x[:, 0], x[:, 1:]
        # --> saliency score per second (+ relevance prior from the null token, change 3)
        sal = (self.sal_p1(mem) * self.sal_p2(g)[:, None]).sum(-1) / math.sqrt(self.d)
        if rel is not None:
            sal = sal + self.rel_w * inverse_sigmoid(rel)
        return mem, sal

    # ===== FORWARD PASS: audio + question -> guesses (start, end, confidence) + saliency =====
    def forward(self, aud, aud_mask, txt, txt_mask):
        # --> (1) project inputs to 256 numbers, then encode them
        a, t = self.aud_proj(aud), self.txt_proj(txt)
        a_pos = sine_pos(aud_mask, self.d)
        mem, sal = self.encode(a, aud_mask, t, txt_mask, a_pos)
        if self.clap_prior:  # zero-shot CLAP similarity (last input channel) as a saliency prior
            sal = sal + self.clap_w * aud[..., -1]
        use_sal = self.cfg.dec_sal_bias or self.cfg.dec_mass_heads
        # --> (2) starting guesses: 10 learned + (change 4) 5 seeded from saliency
        qref = self.query_embed.weight
        if getattr(self.cfg, "sal_queries", False):
            anc = inverse_sigmoid(saliency_anchors(sal, aud_mask, K=self.cfg.n_sal_queries))
            qref = torch.cat([qref[None].expand(len(anc), -1, -1), anc], 1)
        # --> (3) decoder refines all guesses (saliency passed in for changes 1a and 2)
        hs, refs = self.dec(mem, aud_mask == 0, a_pos, qref,
                            sal.masked_fill(aud_mask == 0, -1e4) if use_sal else None, aud_mask)
        # --> (4) read out confidence and (start, end) for every guess
        logits = self.class_embed(hs)  # (nl,B,Nq,2)
        spans = (self.span_embed(hs) + inverse_sigmoid(refs)).sigmoid()
        # --> (5) CHANGE (1b): correct each guess's confidence by the saliency it covers
        if self.cfg.sal_score:
            p = torch.sigmoid(sal) * aud_mask
            delta = torch.stack([self.score_fuse(mass_features(s.detach(), p, aud_mask)[0])[..., 0] for s in spans])
            logits = torch.cat([logits[..., :1] + delta[..., None], logits[..., 1:]], -1)
        # negative pairs (text shifted within batch) for QD-DETR's query-dependent saliency loss
        t_neg, tm_neg = torch.roll(t, -1, 0), torch.roll(txt_mask, -1, 0)
        _, sal_neg = self.encode(a, aud_mask, t_neg, tm_neg, a_pos)
        out = dict(pred_logits=logits[-1], pred_spans=spans[-1], saliency=sal, saliency_neg=sal_neg,
                   aud_mask=aud_mask,
                   aux=[dict(pred_logits=l, pred_spans=s) for l, s in zip(logits[:-1], spans[:-1])])
        return out
