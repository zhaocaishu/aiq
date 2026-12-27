import math

import torch
import torch.nn as nn


class ICLoss(nn.Module):
    """
    Information Coefficient Loss for Stock Selection.

    By default, compute Pearson IC against Blom normal scores of daily returns.
    With rank_targets=False, winsorize returns at the 1st and 99th percentiles.
    """

    def __init__(self, epsilon: float = 1e-8, rank_targets: bool = True):
        super().__init__()
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and greater than zero")
        self.epsilon = epsilon
        self.rank_targets = rank_targets

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes Pearson IC loss across valid stocks in the batch.

        Args:
            preds (torch.Tensor): Predicted scores of shape (N, 1).
            targets (torch.Tensor): Ground truth returns of shape (N, 1).

        Returns:
            torch.Tensor: Scalar one-minus-IC loss. Non-finite pairs are ignored;
            fewer than two valid stocks produce zero loss.
        """
        preds = preds.reshape(-1)
        targets = targets.reshape(-1)
        if preds.numel() != targets.numel():
            raise ValueError("preds and targets must contain the same number of values")

        # Accumulate low-precision inputs in float32 while preserving float64.
        dtype = (
            torch.float64
            if preds.dtype == torch.float64 or targets.dtype == torch.float64
            else torch.float32
        )
        preds = preds.to(dtype=dtype)
        targets = targets.to(dtype=dtype)

        mask = torch.isfinite(preds) & torch.isfinite(targets)
        preds = preds[mask]
        targets = targets[mask]

        N = preds.size(0)
        if N <= 1:
            return preds.sum() * 0.0

        if self.rank_targets:
            # Blom's transform uses one-based ranks, averaged across ties.
            sorted_targets = targets.sort().values
            first = torch.searchsorted(sorted_targets, targets) + 1
            last = torch.searchsorted(sorted_targets, targets, right=True)
            ranks = (first + last).to(dtype) / 2
            targets = torch.special.ndtri((ranks - 0.375) / (N + 0.25))
        else:
            limits = torch.quantile(targets, targets.new_tensor([0.01, 0.99]))
            targets = targets.clamp(min=limits[0], max=limits[1])

        return self.pearson_loss(preds, targets)

    def pearson_loss(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute one minus Pearson IC without transforming the targets."""
        centered_preds = preds - preds.mean()
        centered_targets = targets - targets.mean()
        pred_var = centered_preds.square().mean()
        target_var = centered_targets.square().mean()

        # Clamp each variance before sqrt to keep zero-variance gradients finite.
        denominator = (
            pred_var.clamp_min(self.epsilon).sqrt()
            * target_var.clamp_min(self.epsilon).sqrt()
        )
        covariance = (centered_preds * centered_targets).mean()
        ic = (covariance / denominator).clamp(-1.0, 1.0)

        return 1.0 - ic
