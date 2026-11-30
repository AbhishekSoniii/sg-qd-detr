"""Hungarian matcher + SetCriterion, following Lighthouse's QD-DETR implementation."""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn


# ===== HELPERS: span format conversion and overlap (gIoU) between spans =====
def cxw_to_xx(x):
    return torch.stack([x[..., 0] - x[..., 1] / 2, x[..., 0] + x[..., 1] / 2], -1)


def giou_1d(a, b):
    """a:(N,2) b:(M,2) in xx format -> (N,M) generalized temporal IoU."""
    inter = (torch.min(a[:, None, 1], b[None, :, 1]) - torch.max(a[:, None, 0], b[None, :, 0])).clamp(min=0)
    union = (a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0])[None] - inter
    iou = inter / union.clamp(min=1e-6)
    enc = (torch.max(a[:, None, 1], b[None, :, 1]) - torch.min(a[:, None, 0], b[None, :, 0])).clamp(min=0)
    return iou - (enc - union) / enc.clamp(min=1e-6)


# ===== MATCHING: pair each true moment with its best guesser (cost = 10 x distance - overlap - 4 x confidence) =====
@torch.no_grad()
def hungarian(out, tgt_spans, c_span=10, c_giou=1, c_class=4):
    B, Nq = out["pred_spans"].shape[:2]
    prob = out["pred_logits"].flatten(0, 1).softmax(-1)[:, 0:1]
    sp = out["pred_spans"].flatten(0, 1)
    tg = torch.cat(tgt_spans)
    C = c_span * torch.cdist(sp, tg, p=1) - c_giou * giou_1d(cxw_to_xx(sp), cxw_to_xx(tg)) - c_class * prob
    C = C.view(B, Nq, -1).cpu()
    sizes = [len(t) for t in tgt_spans]
    idx = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
    return [(torch.as_tensor(i, dtype=torch.long), torch.as_tensor(j, dtype=torch.long)) for i, j in idx]


# ===== LOSS FUNCTION: how wrong the guesses and the saliency are =====
class Criterion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("empty_weight", torch.tensor([1.0, cfg.eos_coef]))

    # ===== GUESS LOSSES: start/end (L1 + gIoU) for matched guessers + confidence for all guessers =====
    def span_label_losses(self, out, spans, idx):
        bi = torch.cat([torch.full_like(s, i) for i, (s, _) in enumerate(idx)])
        si = torch.cat([s for s, _ in idx])
        src = out["pred_spans"][bi, si]
        tgt = torch.cat([t[j] for t, (_, j) in zip(spans, idx)])
        l_span = F.l1_loss(src, tgt)
        l_giou = (1 - torch.diag(giou_1d(cxw_to_xx(src), cxw_to_xx(tgt)))).mean()
        logits = out["pred_logits"]
        tc = torch.ones(logits.shape[:2], dtype=torch.long, device=logits.device)
        tc[bi, si] = 0
        # --> CHANGE (5) HONEST CONFIDENCE: target = real overlap (IoU) with the truth instead of 1
        if getattr(self.cfg, "iou_cls", False):  # IoU-aware confidence: matched queries are taught to predict their IoU
            sx, tx = cxw_to_xx(src.detach()), cxw_to_xx(tgt)
            inter = (torch.minimum(sx[:, 1], tx[:, 1]) - torch.maximum(sx[:, 0], tx[:, 0])).clamp(min=0)
            iou = inter / (torch.maximum(sx[:, 1], tx[:, 1]) - torch.minimum(sx[:, 0], tx[:, 0])).clamp(min=1e-6)
            t0 = torch.zeros(logits.shape[:2], device=logits.device)
            t0[bi, si] = iou
            logp = F.log_softmax(logits, -1)
            w = self.empty_weight
            l_cls = -(w[0] * t0 * logp[..., 0] + w[1] * (1 - t0) * logp[..., 1])
            l_cls = l_cls.sum() / (w[0] * t0 + w[1] * (1 - t0)).sum()
        else:
            l_cls = F.cross_entropy(logits.transpose(1, 2), tc, self.empty_weight, reduction="none").mean()
        return self.cfg.span_loss_coef * l_span + self.cfg.giou_loss_coef * l_giou + self.cfg.label_loss_coef * l_cls, \
            dict(span=l_span.item(), giou=l_giou.item(), cls=l_cls.item())

    # ===== SALIENCY LOSS: inside seconds > outside seconds (hinge + ranking), and low everywhere for a wrong question =====
    def saliency_loss(self, out, b):
        m = out["aud_mask"]
        s, s_neg = out["saliency"], out["saliency_neg"]
        loss_neg = (-torch.log(1.0 - torch.sigmoid(s_neg) + 1e-6) * m).sum(1).mean()
        lab = torch.cat([b["sal_all"], torch.zeros_like(b["sal_all"])], 1)
        mm = m.repeat(1, 2)
        sc = torch.cat([s, s_neg], 1)
        sc = mm * sc + (1 - mm) * -1e3
        tau, rank = 0.5, 0.0
        for r in range(1, 12):  # graded-rank contrastive (labels are binary here -> only r=1 active)
            pos = lab >= r
            if pos.sum() == 0:
                continue
            has = pos.sum(1) > 0
            logits = sc / tau
            logits = logits - logits.max(1, keepdim=True)[0]
            logp = logits - torch.log(logits.exp().sum(1, keepdim=True) + 1e-6)
            mlp = (pos * logp * mm).sum(1) / (pos.sum(1) + 1e-6)
            rank = rank + (-mlp * has).mean()
        rank = rank / 12
        bi = torch.arange(len(s), device=s.device)
        ps = torch.stack([s[bi, b["sal_pos"][:, c]] for c in range(2)], 1)
        ns = torch.stack([s[bi, b["sal_neg"][:, c]] for c in range(2)], 1)
        hinge = torch.clamp(self.cfg.saliency_margin + ns - ps, min=0).sum() / (len(ps) * 2) * 2
        return hinge + rank + loss_neg

    # ===== TOTAL LOSS: matching + guess losses for every decoder layer, plus the saliency loss =====
    def forward(self, out, b):
        spans = b["spans"]
        total, logs = 0.0, {}
        for k, o in enumerate([out] + out["aux"]):
            idx = hungarian(o, spans, self.cfg.set_cost_span, self.cfg.set_cost_giou, self.cfg.set_cost_class)
            l, lg = self.span_label_losses(o, spans, idx)
            total = total + l
            if k == 0:
                logs.update(lg)
        ls = self.saliency_loss(out, b)
        logs["sal"] = ls.item()
        total = total + self.cfg.lw_saliency * ls
        logs["total"] = total.item()
        return total, logs
