"""Class-aware, dataset-pooled detection metrics (replaces the per-image, class-agnostic
metrics of the Fall 2025 prototype, see AUDIT F5).

Protocol
- Per frame and per ontology class, detections are sorted by confidence and greedily matched
  to evaluable GT with IoU >= iou_thr (one-to-one).
- An unmatched detection that overlaps an ignore region (IoU >= iou_thr with an ignored GT of
  the same class, or >= 50% of its area inside a class-agnostic DontCare/Misc region) is
  neither TP nor FP.
- AP is the all-point interpolated area under the pooled precision-recall curve.
- Recall / critical recall / precision are reported at an operating confidence threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .kitti_tracking import FrameGT, ONTOLOGY


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def ioa_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over area of a (detections) for regions b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(aa[:, None], 1e-9)


@dataclass
class FrameMatch:
    """Per-detection outcome and per-GT match status for one frame."""
    det_conf: np.ndarray   # (D,)
    det_cls: np.ndarray    # (D,)
    det_state: np.ndarray  # (D,) 1=TP, 0=FP, -1=ignored
    gt_cls: np.ndarray     # (G,)
    gt_critical: np.ndarray  # (G,)
    gt_best_conf: np.ndarray  # (G,) confidence of matched det, 0 if unmatched


def match_frame(boxes: np.ndarray, conf: np.ndarray, cls: np.ndarray, gt: FrameGT,
                iou_thr: float = 0.5) -> FrameMatch:
    D = len(boxes)
    state = np.zeros(D, np.int8)
    gt_conf = np.zeros(len(gt.boxes), np.float32)
    for c in range(len(ONTOLOGY)):
        di = np.where(cls == c)[0]
        if len(di) == 0:
            continue
        di = di[np.argsort(-conf[di], kind="stable")]
        gi = np.where(gt.classes == c)[0]
        ious = iou_matrix(boxes[di], gt.boxes[gi])
        taken = np.zeros(len(gi), bool)
        for r, d in enumerate(di):
            if len(gi):
                cand = np.where(~taken & (ious[r] >= iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(ious[r, cand])]
                    taken[j] = True; state[d] = 1; gt_conf[gi[j]] = conf[d]
                    continue
            state[d] = 0
        # ignore handling for unmatched detections of this class
        fp = di[state[di] == 0]
        if len(fp) and len(gt.ignore_boxes):
            same = gt.ignore_classes == c
            agn = gt.ignore_classes == -1
            ign = np.zeros(len(fp), bool)
            if same.any():
                ign |= (iou_matrix(boxes[fp], gt.ignore_boxes[same]) >= iou_thr).any(1)
            if agn.any():
                ign |= (ioa_matrix(boxes[fp], gt.ignore_boxes[agn]) >= 0.5).any(1)
            state[fp[ign]] = -1
    return FrameMatch(conf.astype(np.float32), cls.astype(np.int64), state, gt.classes, gt.critical, gt_conf)


def average_precision(confs: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(confs) == 0:
        return 0.0
    o = np.argsort(-confs, kind="stable")
    tp = tps[o].astype(np.float64)
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [rec[-1]]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def summarize(matches: Iterable[FrameMatch], op_conf: float = 0.25) -> Dict[str, float]:
    ms = list(matches)
    out: Dict[str, float] = {}
    aps = []
    for c, name in enumerate(ONTOLOGY):
        cf = np.concatenate([m.det_conf[(m.det_cls == c) & (m.det_state >= 0)] for m in ms] or [np.zeros(0)])
        tp = np.concatenate([m.det_state[(m.det_cls == c) & (m.det_state >= 0)] for m in ms] or [np.zeros(0)])
        ngt = int(sum((m.gt_cls == c).sum() for m in ms))
        ap = average_precision(cf, tp, ngt)
        out[f"AP50_{name}"] = ap; out[f"nGT_{name}"] = ngt
        g = np.concatenate([m.gt_best_conf[m.gt_cls == c] for m in ms] or [np.zeros(0)])
        out[f"recall_{name}"] = float((g >= op_conf).mean()) if len(g) else float("nan")
        if not np.isnan(ap):
            aps.append(ap)
    out["mAP50"] = float(np.mean(aps)) if aps else float("nan")
    gc = np.concatenate([m.gt_best_conf[m.gt_critical] for m in ms] or [np.zeros(0)])
    out["n_critical"] = int(len(gc))
    out["critical_recall"] = float((gc >= op_conf).mean()) if len(gc) else float("nan")
    out["critical_missed"] = int((gc < op_conf).sum())
    ga = np.concatenate([m.gt_best_conf for m in ms] or [np.zeros(0)])
    tp_op = sum(int(((m.det_state == 1) & (m.det_conf >= op_conf)).sum()) for m in ms)
    fp_op = sum(int(((m.det_state == 0) & (m.det_conf >= op_conf)).sum()) for m in ms)
    out["recall"] = float((ga >= op_conf).mean()) if len(ga) else float("nan")
    out["precision"] = tp_op / max(tp_op + fp_op, 1)
    r, p = out["recall"], out["precision"]
    out["F1"] = 2 * p * r / max(p + r, 1e-12)
    out["frames"] = len(ms)
    return out


def frame_critical_missed(m: FrameMatch, op_conf: float = 0.25) -> int:
    return int(((m.gt_best_conf < op_conf) & m.gt_critical).sum())
