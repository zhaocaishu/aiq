from inspect import signature
from pathlib import Path

import numpy as np
import torch
import yaml

from aiq.dataset.dataset import TSDataset
from aiq.layers import PPNet
from aiq.losses import HybridLoss, MarginRankingLoss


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

    assert scores.shape == (n, params["num_labels"])
    assert torch.isfinite(scores).all()
    loss = HybridLoss()(scores, torch.linspace(-1, 1, n).unsqueeze(1))
    assert torch.isfinite(loss)
    loss.backward()
    for x in (
        ts,
        cs,
        model.industry_prediction_head.weight,
        model.style_prediction_head.weight,
        model.prediction_heads[0].weight,
    ):
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0


def test_hybrid_loss_uses_winsorized_ic_and_raw_return_ranks():
    scores = torch.linspace(-1, 1, 101, dtype=torch.float64)
    returns = scores**3
    returns[0], returns[-1] = -100, 100
    # Rank the worst return first so clipping it would change the MR penalty.
    scores[0] = 2
    # With 101 sorted observations, the 1st and 99th percentiles are exact.
    clipped = returns.clamp(returns[1], returns[-2])
    ic = torch.corrcoef(torch.stack([scores, clipped]))[0, 1]
    mr = MarginRankingLoss(top_k=30)(scores, returns)
    torch.testing.assert_close(HybridLoss()(scores, returns), 1 - ic + 0.3 * mr)
