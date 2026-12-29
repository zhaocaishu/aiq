import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKLoss(nn.Module):
    """Negative soft TopK portfolio return relative to the daily stock pool."""

    def __init__(self, top_k: int = 30, tau: float = 0.05):
        super(TopKLoss, self).__init__()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and greater than zero")
        self.top_k = top_k
        self.tau = tau

    def _threshold(self, scores: torch.Tensor) -> torch.Tensor:
        """Solve sum(sigmoid((scores - threshold) / tau)) = top_k."""
        with torch.no_grad():
            offset = self.tau * math.log((scores.numel() - self.top_k) / self.top_k)
            lower = scores.min() + offset
            upper = scores.max() + offset
            for _ in range(56 if scores.dtype == torch.float64 else 32):
                threshold = (lower + upper) / 2
                probs = torch.sigmoid((scores - threshold) / self.tau)
                mass = probs.sum()
                lower = torch.where(mass >= self.top_k, threshold, lower)
                upper = torch.where(mass <= self.top_k, threshold, upper)

            # Implicit derivative of the fixed-mass constraint with respect to scores.
            slope = probs * (1 - probs)
            derivative = slope / slope.sum().clamp_min(torch.finfo(scores.dtype).tiny)

        return threshold + (derivative * (scores - scores.detach())).sum()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the loss for one daily cross-section using raw returns."""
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
            raise FloatingPointError("Non-finite model predictions detected")

        valid = torch.isfinite(targets)
        returns = targets[valid]
        if preds.numel() <= self.top_k or returns.numel() < 2:
            return preds.sum() * 0.0

        centered = preds - preds.mean()
        scores = centered / centered.square().mean().clamp_min(1e-8).sqrt()
        logits = (scores - self._threshold(scores)) / self.tau

        # Select on the full pool, then normalize observed sigmoid weights in log space.
        weights = F.logsigmoid(logits[valid]).softmax(dim=0)
        return -(weights * (returns - returns.mean())).sum()
