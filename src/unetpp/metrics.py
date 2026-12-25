"""Hybrid loss and pixel-pooled segmentation metrics."""

import numpy as np
import torch
from torch.nn import functional

THRESHOLDS = [t / 100 for t in range(50, 100, 5)]  # 0.50, 0.55, ..., 0.95


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """0.5 * cross-entropy + (1 - soft Dice), as in the authors' code."""
    bce = functional.binary_cross_entropy_with_logits(logits, target)
    prob = logits.sigmoid()
    dice = (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    return 0.5 * bce + (1 - dice)


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 1.0  # both masks empty: perfect agreement


class PooledMetrics:
    """Count pixels over many images, then compute the metrics once."""

    def __init__(self):
        # For every threshold: [true pos, false pos, false neg, true neg].
        self.counts = {t: [0, 0, 0, 0] for t in THRESHOLDS}

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        prob, target = np.asarray(prob), np.asarray(target).astype(bool)
        for t, count in self.counts.items():
            pred = prob > t
            cells = [pred & target, pred & ~target, ~pred & target, ~pred & ~target]
            for i, cell in enumerate(cells):
                count[i] += int(cell.sum())

    def compute(self) -> dict:
        ious = []
        for tp, fp, fn, tn in self.counts.values():
            nucleus = _ratio(tp, tp + fp + fn)
            background = _ratio(tn, tn + fp + fn)
            ious.append((nucleus + background) / 2)
        tp, fp, fn, _ = self.counts[0.5]
        return {
            "mean_iou": sum(ious) / len(ious),
            "dice": _ratio(2 * tp, 2 * tp + fp + fn),
            "fg_iou": _ratio(tp, tp + fp + fn),
        }
