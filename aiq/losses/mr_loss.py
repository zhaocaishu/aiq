from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarginRankingLoss(nn.Module):
    """Pairwise ranking loss for one daily cross-section.

    Compare the predicted TopK with the next K stocks. Realized return gaps
    weight each pair, counting shortfalls below the day's Kth-lowest return twice.
    """

    def __init__(self, top_k: int = 30):
        super().__init__()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        self.top_k = top_k

    @torch.no_grad()
    def _sample_pairs(self, preds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        order = torch.argsort(preds, descending=True, stable=True)
        pair_i = order[: self.top_k].repeat_interleave(self.top_k)
        pair_j = order[self.top_k : 2 * self.top_k].repeat(self.top_k)
        return pair_i, pair_j

    def _pair_loss(
        self,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        cutoff = targets.kthvalue(self.top_k).values
        adjusted_targets = targets - (cutoff - targets).clamp_min(0)
        diff_r = adjusted_targets[pair_i] - adjusted_targets[pair_j]
        diff_s = preds[pair_i] - preds[pair_j]

        weights = diff_r.abs()
        loss = F.softplus(-diff_r.sign() * diff_s)
        # Tied returns have zero weight, including when all pairs are tied.
        weight_sum = weights.sum()
        return (weights * loss).sum() / weight_sum.masked_fill(weight_sum == 0, 1)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the pairwise loss for predictions and returns of shape (N, 1)."""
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

        if preds.numel() < 2 * self.top_k:
            return preds.sum() * 0.0

        pair_i, pair_j = self._sample_pairs(preds)

        centered_preds = preds - preds.mean()
        preds = centered_preds / centered_preds.square().mean().clamp_min(1e-8).sqrt()
        return self._pair_loss(pair_i, pair_j, preds, targets)
