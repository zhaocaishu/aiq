import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeadTailLoss(nn.Module):
    """Combined head-entry and tail-exclusion loss for one daily cross-section."""

    def __init__(
        self,
        top_k: int = 30,
        tau: float = 1.0,
        head_loss_weight: float = 0.3,
        tail_loss_weight: float = 0.1,
    ):
        super().__init__()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and greater than zero")
        if not math.isfinite(head_loss_weight) or head_loss_weight < 0:
            raise ValueError("head_loss_weight must be finite and non-negative")
        if not math.isfinite(tail_loss_weight) or tail_loss_weight < 0:
            raise ValueError("tail_loss_weight must be finite and non-negative")
        self.top_k = top_k
        self.tau = tau
        self.head_loss_weight = head_loss_weight
        self.tail_loss_weight = tail_loss_weight

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = preds.reshape(-1)
        targets = targets.reshape(-1)
        if preds.numel() != targets.numel():
            raise ValueError("preds and targets must contain the same number of values")

        dtype = (
            torch.float64
            if preds.dtype == torch.float64 or targets.dtype == torch.float64
            else torch.float32
        )
        preds = preds.to(dtype=dtype)
        targets = targets.to(dtype=dtype)

        if not torch.isfinite(preds).all():
            bad_count = (~torch.isfinite(preds)).sum().item()
            raise FloatingPointError(
                f"Non-finite model predictions detected: {bad_count} values"
            )

        valid = torch.isfinite(targets)
        preds = preds[valid]
        targets = targets[valid]

        n = preds.numel()
        if n < 2 * self.top_k or torch.all(targets == targets[0]):
            return preds.sum() * 0.0

        preds = (preds - preds.mean()) / preds.std(unbiased=False).clamp_min(1e-6)
        x = preds.unsqueeze(0)
        x_k, _ = torch.kthvalue(x=-x, k=self.top_k, dim=1)
        x_k_plus_1, _ = torch.kthvalue(x=-x, k=self.top_k + 1, dim=1)
        threshold = ((x_k + x_k_plus_1) / 2.0).unsqueeze(1)
        logits = ((x + threshold) / self.tau).reshape(-1)

        head_indices = torch.topk(targets, k=self.top_k).indices
        tail_indices = torch.topk(targets, k=self.top_k, largest=False).indices
        head_loss = F.softplus(-logits[head_indices]).mean()
        tail_loss = F.softplus(logits[tail_indices]).mean()
        return self.head_loss_weight * head_loss + self.tail_loss_weight * tail_loss
