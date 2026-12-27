from inspect import signature
from pathlib import Path

import numpy as np
import torch
import yaml

from aiq.dataset.dataset import TSDataset
from aiq.layers import PPNet
from aiq.losses import HybridLoss, TopKLoss


def test_ppnet_forward_and_backward():
    path = Path(__file__).resolve().parents[1] / "configs" / "ppnet.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    params = config["model"]["kwargs"]
    seq_len = config["dataset"]["kwargs"]["seq_len"]
    n = 64

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = PPNet(**{key: params[key] for key in signature(PPNet).parameters})
        ts = torch.randn(n, seq_len, params["d_ts_feat"], requires_grad=True)
        cs = torch.randn(n, params["d_cs_feat"], requires_grad=True)
        market = torch.randn(1, seq_len, params["d_mkt_feat"]).expand(n, -1, -1)
        industry_ids = torch.stack((torch.arange(n) % 4, torch.arange(n) % 8), dim=1)
        basis = torch.from_numpy(
            TSDataset._build_factor_basis(
                industry_ids[:, 0].numpy(),
                np.random.default_rng(42).normal(size=(n, 4)),
            )
        )
        scores = model(ts, cs, market, basis, industry_ids)

    regime_query = model.temporal_attn.regime_query_proj.weight
    assert torch.count_nonzero(regime_query) == 0
    assert scores.shape == (n, params["num_labels"])
    assert torch.isfinite(scores).all()
    loss = HybridLoss()(scores, torch.linspace(-1, 1, n).unsqueeze(1))
    assert torch.isfinite(loss)
    loss.backward()
    tensors = [ts, cs, regime_query, model.prediction_heads[0].weight]
    if model.use_factor_decomposition:
        tensors.extend(
            [model.industry_prediction_head.weight, model.style_prediction_head.weight]
        )
    for x in tensors:
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0


def test_hybrid_loss_uses_blom_ic_and_topk_returns():
    scores = torch.linspace(-1, 1, 101, dtype=torch.float64)
    returns = scores**3
    returns[0], returns[-1] = -100, 100
    # Rank the worst return first so clipping it would change the portfolio return.
    scores[0] = 2
    ranks = torch.arange(1, len(returns) + 1, dtype=returns.dtype)
    # The three tied returns share the midpoint of ranks 50 to 52.
    returns[49:52] = 0
    ranks[49:52] = 51
    targets = torch.special.ndtri((ranks - 0.375) / (len(returns) + 0.25))
    ic = torch.corrcoef(torch.stack([scores, targets]))[0, 1]
    topk = TopKLoss(top_k=30)(scores, returns)
    torch.testing.assert_close(HybridLoss()(scores, returns), 1 - ic + 0.3 * topk)
