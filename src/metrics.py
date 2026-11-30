"""Moment-retrieval metrics matching the QVHighlights / Lighthouse standalone eval:
R1@IoU (top-1 vs best-matching GT window) and ActivityNet-style mAP over IoU 0.5:0.05:0.95 (top-10 preds)."""
import numpy as np

# ===== OFFICIAL-STYLE EVALUATION: R1@IoU and mAP over IoU thresholds 0.5 ... 0.95 =====
THDS = [round(x, 2) for x in np.linspace(0.5, 0.95, 10)]


# ===== overlap (IoU) between every predicted and every true span =====
def iou_cross(p, g):
    p, g = np.asarray(p, float), np.asarray(g, float)
    inter = np.clip(np.minimum(p[:, None, 1], g[None, :, 1]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None)
    union = (p[:, 1] - p[:, 0])[:, None] + (g[:, 1] - g[:, 0])[None] - inter
    return inter / np.clip(union, 1e-9, None)


# ===== average precision from a precision/recall curve =====
def interp_ap(prec, rec):
    mprec = np.hstack([[0], prec, [0]])
    mrec = np.hstack([[0], rec, [1]])
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx]))


# ===== mAP: how well the ranked list of guesses finds the true moments =====
def ap_detection(gt, pred, thds=THDS):
    """gt: (G,2), pred: (P,3) [st,ed,score] -> AP per threshold."""
    ap = np.zeros(len(thds))
    if len(pred) == 0:
        return ap
    pred = np.asarray(sorted(pred, key=lambda x: -x[2]), float)
    ious = iou_cross(pred[:, :2], gt)
    tp = np.zeros((len(thds), len(pred)))
    fp = np.zeros((len(thds), len(pred)))
    lock = -np.ones((len(thds), len(gt)))
    for i in range(len(pred)):
        order = np.argsort(-ious[i])
        for t, thr in enumerate(thds):
            for j in order:
                if ious[i, j] < thr:
                    fp[t, i] = 1
                    break
                if lock[t, j] >= 0:
                    continue
                tp[t, i] = 1
                lock[t, j] = i
                break
            if tp[t, i] == 0 and fp[t, i] == 0:
                fp[t, i] = 1
    tpc, fpc = np.cumsum(tp, 1), np.cumsum(fp, 1)
    rec = tpc / len(gt)
    prec = tpc / (tpc + fpc)
    return np.array([interp_ap(prec[t], rec[t]) for t in range(len(thds))])


# ===== ALL METRICS for a set of predictions: R1@0.3/0.5/0.7, mAP@0.5/0.75, mAP, mIoU =====
def evaluate(preds, gts):
    """preds: {qid: [[st,ed,score],...] sorted desc}, gts: {qid: [[st,ed],...]}."""
    qids = list(gts)
    aps, r1 = [], []
    for q in qids:
        p, g = preds[q], np.asarray(gts[q], float)
        aps.append(ap_detection(g, p[:10]))
        r1.append(iou_cross([p[0][:2]], g)[0].max())
    aps, r1 = np.array(aps).mean(0), np.array(r1)
    res = {f"R1@{t}": 100 * float(np.mean(r1 >= t)) for t in (0.3, 0.5, 0.7)}
    res.update({"mAP@0.5": 100 * aps[0], "mAP@0.75": 100 * aps[5], "mAP": 100 * aps.mean(),
                "mIoU": 100 * float(r1.mean())})
    return res
