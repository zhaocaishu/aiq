import torch
import torch.nn as nn

from .ic_loss import ICLoss
from .topk_loss import TopKLoss


class HybridLoss(nn.Module):
    """
    Rank IC with separate TopK losses for the highest and lowest returns.

    Args:
        head_loss_weight (float): Weight for the top-return loss.
        tail_loss_weight (float): Weight for the bottom-return loss.
    """

    def __init__(self, head_loss_weight: float = 0.3, tail_loss_weight: float = 0.1):
        super().__init__()
        self.head_loss_weight = head_loss_weight
        self.tail_loss_weight = tail_loss_weight

        self.main_loss_fn = ICLoss()
        self.topk_loss_fn = TopKLoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the hybrid loss.

        Args:
            preds (torch.Tensor): Predicted scores, shape (N, 1)
            targets (torch.Tensor): Ground truth values (stock returns), shape (N, 1)

        Returns:
            torch.Tensor: A scalar tensor representing the weighted sum of losses
        """
        # Main loss component
        main_loss = self.main_loss_fn(preds, targets)

        if not torch.isfinite(preds).all():
            bad_count = (~torch.isfinite(preds)).sum().item()
            raise FloatingPointError(
                f"Non-finite model predictions detected: {bad_count} values"
            )

        valid = torch.isfinite(targets).reshape(-1)
        targets = targets.reshape(-1, 1)[valid].to(main_loss.dtype)
        if (
            targets.numel() < 2 * self.topk_loss_fn.top_k
            or targets.min() == targets.max()
        ):
            return main_loss

        preds = preds.reshape(-1, 1)[valid].to(main_loss.dtype)
        head_loss = self.topk_loss_fn(preds, targets)
        tail_loss = self.topk_loss_fn(-preds, -targets)

        # Combined total loss
        total_loss = (
            main_loss
            + self.head_loss_weight * head_loss
            + self.tail_loss_weight * tail_loss
        )

        return total_loss
