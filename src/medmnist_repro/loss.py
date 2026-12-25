"""Logit-adjusted cross-entropy (Menon et al., 2021) for imbalanced classes."""

import torch
import torch.nn.functional as F


def class_log_prior(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Log of each class's share of the labels."""
    counts = torch.bincount(labels, minlength=num_classes).float()
    return torch.log(counts / counts.sum())


def logit_adjusted_ce(logits, targets, log_prior, tau: float):
    """Cross-entropy on logits + tau * log prior; tau=0 is plain cross-entropy."""
    if tau == 0:  # also avoids 0 * -inf for an absent class
        return F.cross_entropy(logits, targets)
    return F.cross_entropy(logits + tau * log_prior, targets)
