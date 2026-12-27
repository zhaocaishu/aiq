import torch
import torch.nn as nn

from .ic_loss import ICLoss
from .topk_loss import TopKLoss


class HybridLoss(nn.Module):
    """Daily Blom IC, soft TopK return and risk-residual Pearson IC."""

    def __init__(self, aux_loss_weight: float = 0.5, residual_ic_weight: float = 0.2):
        super().__init__()
        self.aux_loss_weight = aux_loss_weight
        self.residual_ic_weight = residual_ic_weight

        self.main_loss_fn = ICLoss()
        self.aux_loss_fn = TopKLoss()

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        factor_basis=None,
        risk_mask=None,
    ) -> torch.Tensor:
        main_loss = self.main_loss_fn(preds, targets)
        aux_loss = self.aux_loss_fn(preds, targets)
        total_loss = main_loss + self.aux_loss_weight * aux_loss
        if factor_basis is None or self.residual_ic_weight == 0:
            return total_loss

        # Regress scores and raw returns on the same complete cross-section.
        values = torch.stack((preds.flatten(), targets.flatten()), dim=1)
        valid = torch.isfinite(values[:, 1])
        if risk_mask is not None:
            valid &= risk_mask
        values = values[valid].to(main_loss.dtype)
        basis = factor_basis[valid].to(main_loss.dtype)
        if len(values) <= basis.size(1) + 1:
            return total_loss

        # Restricting the orthonormal basis to a subset breaks orthogonality.
        inverse = basis.T if len(basis) == valid.numel() else torch.linalg.pinv(basis)
        residuals = values - basis @ (inverse @ values)
        residual_loss = self.main_loss_fn.pearson_loss(residuals[:, 0], residuals[:, 1])
        return total_loss + self.residual_ic_weight * residual_loss
