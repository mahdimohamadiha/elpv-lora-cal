from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardCrossEntropyLoss(nn.Module):
    """Cross-entropy strictly evaluated in float32 for numerical stability under FP16 AMP."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), targets.long())


class LogitAdjustedCrossEntropyLoss(nn.Module):
    """Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021) computed strictly in float32.

    During training, shifts logits by tau * log(pi_y) where pi_y is the empirical
    class frequency of the training fold. No inference-time overhead is added.
    """

    def __init__(self, class_counts: Sequence[int], tau: float = 1.0, eps: float = 1e-12) -> None:
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.float64)
        if np.any(counts <= 0):
            raise ValueError(f"All class counts must be positive, got {counts}")
        priors = counts / counts.sum()
        log_prior = np.log(priors + eps).astype(np.float32)
        self.register_buffer("log_prior", torch.from_numpy(log_prior))
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        adjusted_logits = logits_f32 + self.tau * self.log_prior.to(
            device=logits_f32.device, dtype=torch.float32
        )
        return F.cross_entropy(adjusted_logits, targets.long())


def build_loss(cfg: dict, train_class_counts: Sequence[int]) -> nn.Module:
    """Instantiate configured loss function."""
    lcfg = cfg["loss"]
    loss_type = str(lcfg.get("type", "logit_adjusted")).lower()
    if loss_type == "logit_adjusted":
        return LogitAdjustedCrossEntropyLoss(
            class_counts=train_class_counts,
            tau=float(lcfg.get("tau", 1.0)),
        )
    if loss_type == "ce":
        return StandardCrossEntropyLoss()
    raise ValueError(f"Unsupported loss type: {loss_type}")
