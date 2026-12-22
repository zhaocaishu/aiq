from .topk_loss import TopKLoss
from .ic_loss import ICLoss
from .pr_loss import PRLoss
from .hybrid_loss import HybridLoss

MarginRankingLoss = PRLoss

__all__ = [
    "TopKLoss",
    "ICLoss",
    "PRLoss",
    "HybridLoss"
]
