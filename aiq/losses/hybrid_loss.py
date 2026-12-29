import torch
import torch.nn as nn

from .ic_loss import ICLoss
from .topk_loss import TopKLoss


class HybridLoss(nn.Module):
    """Daily Blom IC and soft TopK return loss."""

    def __init__(self, aux_loss_weight: float = 0.3):
        super().__init__()
        self.aux_loss_weight = aux_loss_weight

        self.main_loss_fn = ICLoss()
        self.aux_loss_fn = TopKLoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        main_loss = self.main_loss_fn(preds, targets)
        aux_loss = self.aux_loss_fn(preds, targets)
        return main_loss + self.aux_loss_weight * aux_loss
