from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarginRankingLoss(nn.Module):
    """Pairwise ranking loss for one daily cross-section.

    Compare the predicted TopK with the next K stocks. Weight each pair by
    the absolute difference in cross-sectional return percentile ranks.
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
        target_ranks: torch.Tensor,
    ) -> torch.Tensor:
        diff_r = (targets[pair_i] - targets[pair_j]).detach()
        diff_s = preds[pair_i] - preds[pair_j]

        weights = (target_ranks[pair_i] - target_ranks[pair_j]).abs()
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

        if preds.numel() < 2 * self.top_k:
            return preds.sum() * 0.0

        # Group membership depends only on predicted scores.
        pair_i, pair_j = self._sample_pairs(preds)
        valid = torch.isfinite(targets)
        valid_pairs = valid[pair_i] & valid[pair_j]
        if not valid_pairs.any():
            return preds.sum() * 0.0

        # Equal returns share the midpoint of their cross-sectional ranks.
        valid_targets = targets[valid]
        _, groups, counts = torch.unique(
            valid_targets, sorted=True, return_inverse=True, return_counts=True
        )
        first_ranks = counts.cumsum(dim=0) - counts
        midranks = first_ranks + (counts - 1).to(dtype) / 2
        target_ranks = torch.zeros_like(targets)
        target_ranks[valid] = midranks[groups] / (valid_targets.numel() - 1)

        centered_preds = preds - preds[valid].mean()
        variance = centered_preds[valid].square().mean()
        preds = centered_preds / variance.clamp_min(1e-8).sqrt()
        return self._pair_loss(
            pair_i[valid_pairs], pair_j[valid_pairs], preds, targets, target_ranks
        )
