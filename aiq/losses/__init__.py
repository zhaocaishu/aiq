from .topk_loss import TopKLoss
from .ic_loss import ICLoss
from .mr_loss import MarginRankingLoss
from .head_tail_loss import HeadTailLoss
from .hybrid_loss import HybridLoss

__all__ = [
    "TopKLoss",
    "ICLoss",
    "MarginRankingLoss",
    "HeadTailLoss",
    "HybridLoss"
]
