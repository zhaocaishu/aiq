import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarginRankingLoss(nn.Module):
    """Hard-negative pairwise ranking loss for one daily cross-section.

    Realized TopK stocks are paired with the highest-scoring stocks from the
    realized bottom quantile. Pair selection follows the current predictions,
    so the objective focuses on weak stocks that the model is most likely to
    select by mistake rather than only on the realized BottomK.
    """

    def __init__(self, top_k: int = 50, negative_quantile: float = 0.3):
        super().__init__()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not math.isfinite(negative_quantile) or not 0 < negative_quantile <= 1:
            raise ValueError("negative_quantile must be in (0, 1]")

        self.top_k = top_k
        self.negative_quantile = negative_quantile

    @torch.no_grad()
    def _sample_pairs(
        self, preds: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = preds.numel()
        positive = torch.argsort(targets, descending=True, stable=True)[: self.top_k]

        candidate_count = min(n, math.ceil(n * self.negative_quantile))
        candidates = torch.argsort(targets, stable=True)[:candidate_count]

        # Keep positives and negatives disjoint even for large quantiles/ties.
        is_positive = torch.zeros(n, dtype=torch.bool, device=preds.device)
        is_positive[positive] = True
        candidates = candidates[~is_positive[candidates]]
        if candidates.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=preds.device)
            return empty, empty

        negative_count = min(self.top_k, candidates.numel())
        hard_order = torch.argsort(
            preds[candidates], descending=True, stable=True
        )
        negative = candidates[hard_order[:negative_count]]

        pair_i = positive.repeat_interleave(negative.numel())
        pair_j = negative.repeat(positive.numel())
        return pair_i, pair_j

    def _pair_loss(
        self,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if pair_i.numel() == 0:
            return None

        # Tied labels do not define a pairwise direction.
        pair_mask = targets[pair_i] > targets[pair_j]
        pair_i = pair_i[pair_mask]
        pair_j = pair_j[pair_mask]
        if pair_i.numel() == 0:
            return None

        diff_s = preds[pair_i] - preds[pair_j]
        return F.softplus(-diff_s).mean()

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

        n = preds.numel()
        if n < 2 * self.top_k or torch.all(targets == targets[0]):
            return preds.sum() * 0.0

        pair_i, pair_j = self._sample_pairs(preds, targets)

        centered_preds = preds - preds.mean()
        preds = centered_preds / centered_preds.square().mean().clamp_min(1e-8).sqrt()

        loss = self._pair_loss(pair_i, pair_j, preds, targets)
        if loss is None:
            return preds.sum() * 0.0
        return loss
