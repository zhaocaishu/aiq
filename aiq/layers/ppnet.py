import math

import torch
from torch import nn

from .embed import DataEmbedding


class TemporalAttention(nn.Module):
    """由市场状态和个股截面特征共同调节的时间注意力。

    Args:
        d_model: 时序特征维度 D。
        d_regime: regime embedding 维度。
        d_cs: 个股截面特征维度。

    Inputs:
        z: 历史时序特征，形状 [N, T, D]。
        regime_current: 最后一天的 regime embedding，形状 [N, d_regime]。
        cs_features: 当日个股截面特征，形状 [N, d_cs]。

    Returns:
        聚合后的时序特征，形状 [N, D]。
    """

    def __init__(self, d_model, d_regime, d_cs):
        super().__init__()
        self.q_trans = nn.Linear(d_model, d_model, bias=False)
        self.k_trans = nn.Linear(d_model, d_model, bias=False)
        self.scale = math.sqrt(d_model)

        # 两个条件投影均从零开始，初始查询只依赖时序状态。
        self.regime_query_proj = nn.Linear(d_regime, d_model, bias=False)
        nn.init.zeros_(self.regime_query_proj.weight)

        # 保持相同随机种子下后续网络层的初始化不变。
        with torch.random.fork_rng(devices=[]):
            self.cs_query_proj = nn.Linear(d_cs, d_model, bias=False)
        nn.init.zeros_(self.cs_query_proj.weight)

    def forward(self, z, regime_current, cs_features):
        query = (
            self.q_trans(z[:, -1, :])
            + self.regime_query_proj(regime_current)
            + self.cs_query_proj(cs_features)
        )  # [N, D]
        keys = self.k_trans(z)  # [N, T, D]

        scores = torch.matmul(keys, query.unsqueeze(-1)).squeeze(-1) / self.scale
        lam = torch.softmax(scores, dim=1).unsqueeze(1)  # [N, 1, T]
        return torch.matmul(lam, z).squeeze(1)  # [N, D]


class CrossAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, q, k, v):
        N, T, D = k.shape

        q = self.q_proj(q).view(N, self.nhead, self.head_dim)
        k = self.k_proj(k).view(N, T, self.nhead, self.head_dim)
        v = self.v_proj(v).view(N, T, self.nhead, self.head_dim)

        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        q = q.unsqueeze(2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = out.squeeze(2).reshape(N, D)

        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class RegimeEncoder(nn.Module):
    def __init__(
        self,
        d_mkt: int,
        d_regime: int = 32,
        d_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(d_mkt, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_regime),
        )

        self.skip_proj = nn.Linear(d_mkt, d_regime, bias=False)

        self.output_norm = nn.LayerNorm(d_regime)
        self.regime_scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, market_state_features):
        residual = self.skip_proj(market_state_features)
        nonlinear = self.encoder(market_state_features)

        regime = residual + self.regime_scale * nonlinear
        return self.output_norm(regime)


class MarketFiLM(nn.Module):
    """
    使用统一 Regime Embedding 对特征流进行 FiLM 调制。

    h' = (1 + gamma) * h + beta
    """

    def __init__(
        self,
        d_regime: int,
        d_feat: int,
        d_hidden: int = 64,
    ):
        super().__init__()

        self.adapter = nn.Sequential(
            nn.Linear(d_regime, d_hidden),
            nn.SiLU(),
        )

        self.gamma = nn.Linear(d_hidden, d_feat)
        self.beta = nn.Linear(d_hidden, d_feat)

        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)

        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, regime_embedding):
        # x: [N, d_feat] 或 [N, T, d_feat]
        # regime_embedding: [N, d_regime] 或 [N, T, d_regime]
        z = self.adapter(regime_embedding)

        gamma = self.gamma(z)
        beta = self.beta(z)

        if x.dim() == 3:
            if gamma.dim() == 2:
                gamma = gamma.unsqueeze(1)  # [N, 1, d_feat]
                beta = beta.unsqueeze(1)
        elif x.dim() == 2:
            if gamma.dim() == 3:
                raise ValueError(
                    "For 2D feature x, regime_embedding must be 2D. "
                    "Please aggregate the temporal regime before calling."
                )
        else:
            raise ValueError("x must be either 2D or 3D")

        return (1.0 + gamma) * x + beta


class FusionBlock(nn.Module):
    def __init__(self, d_temporal, d_cs, d_model, dropout=0.1):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(d_temporal)

        d_in = d_temporal + d_cs
        self.proj = nn.Linear(d_in, d_model) if d_in != d_model else nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = MLP(hidden_size=d_model, intermediate_size=d_model * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, temporal_features, cs_features):
        temporal_features = self.temporal_norm(temporal_features)
        x = torch.cat([temporal_features, cs_features], dim=-1)
        x = self.proj(x)
        return x + self.dropout(self.mlp(self.norm(x)))


class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(p=dropout)

        self.o_proj = nn.Linear(d_model, d_model)
        self.mlp = MLP(d_model, 2 * d_model)
        self.input_layernorm = nn.LayerNorm(d_model, eps=1e-5)
        self.post_attention_layernorm = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, x):
        residual = x
        hidden_states = self.input_layernorm(x)
        B, S, D = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.nhead, self.head_dim).transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, S, D)

        hidden_states = self.o_proj(out)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class SAttention(nn.Module):
    def __init__(self, d_model, d_emb, nhead, dropout):
        super().__init__()
        assert d_model % nhead == 0

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.o_proj = nn.Linear(d_model, d_model)

        self.mlp = MLP(d_model, 2 * d_model)

        self.input_layernorm = nn.LayerNorm(d_model, eps=1e-5)
        self.post_attention_layernorm = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, x):
        """
        x: (N, D)
        """

        residual = x
        x = self.input_layernorm(x)

        # (N, D)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # -> (H, N, Dh)
        q = q.view(-1, self.nhead, self.head_dim).transpose(0, 1)
        k = k.view(-1, self.nhead, self.head_dim).transpose(0, 1)
        v = v.view(-1, self.nhead, self.head_dim).transpose(0, 1)

        # (H, N, N)
        attn_logits = torch.matmul(q, k.transpose(-1, -2))
        attn_logits *= self.scale

        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # (H, N, Dh)
        attn_out = torch.matmul(attn_weights, v)

        # -> (N, D)
        hidden_states = attn_out.transpose(0, 1).contiguous().view(-1, self.d_model)

        hidden_states = self.o_proj(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        return residual + hidden_states


class PPNet(nn.Module):
    def __init__(
        self,
        d_ts_feat,
        d_cs_feat,
        d_fund_feat,
        d_mkt_feat,
        d_emb,
        d_model,
        t_nhead,
        s_nhead,
        dropout,
        beta,
        num_labels,
    ):
        super().__init__()
        self.use_factor_decomposition = False

        # Feature Dimensions
        self.d_temporal_hidden = d_model // 4
        self.d_fusion_input = self.d_temporal_hidden + d_cs_feat

        # Market Regime Encoder
        d_regime = 32

        self.regime_encoder = RegimeEncoder(
            d_mkt=d_mkt_feat,
            d_regime=d_regime,
            d_hidden=64,
            dropout=0.1,
        )

        # Regime-Conditioned Feature Modulation
        self.cs_film = MarketFiLM(
            d_regime=d_regime,
            d_feat=d_cs_feat,
            d_hidden=64,
        )

        # Temporal Encoder (Intra-stock) for daily data
        self.data_embedding = DataEmbedding(
            c_in=d_ts_feat,
            d_model=self.d_temporal_hidden,
            dropout=0.1,
        )
        self.temporal_layers = nn.Sequential(
            *[
                TAttention(
                    d_model=self.d_temporal_hidden, nhead=t_nhead, dropout=dropout
                )
                for _ in range(2)
            ]
        )
        self.temporal_attn = TemporalAttention(
            d_model=self.d_temporal_hidden,
            d_regime=d_regime,
            d_cs=d_cs_feat,
        )

        # Fusion Encoder (Temporal + Cross-Sectional Feature Integration)
        self.fusion_block = FusionBlock(
            d_temporal=self.d_temporal_hidden,
            d_cs=d_cs_feat,
            d_model=d_model,
            dropout=dropout,
        )

        # Spatial Encoder (Inter-stock)
        self.spatial_encoder = SAttention(
            d_model=d_model,
            d_emb=d_emb,
            nhead=s_nhead,
            dropout=dropout,
        )

        # Prediction heads
        self.prediction_heads = nn.ModuleList(
            [nn.Linear(d_model, 1, bias=False) for _ in range(num_labels)]
        )
        if self.use_factor_decomposition:
            self.industry_prediction_head = nn.Linear(d_model, num_labels, bias=False)
            self.style_prediction_head = nn.Linear(d_model, num_labels, bias=False)

    @staticmethod
    def _industry_mean(x, industry_ids):
        """Return the daily industry mean for each stock."""
        _, group, counts = torch.unique(
            industry_ids, return_inverse=True, return_counts=True
        )
        sums = x.new_zeros(counts.numel(), x.size(1))
        sums.index_add_(0, group, x)
        return (sums / counts[:, None])[group]

    @staticmethod
    def _decompose_by_factors(x, stock_factor_basis):
        """Split a cross-section into common and stock-specific components."""
        common = stock_factor_basis @ (stock_factor_basis.T @ x)
        return common, x - common

    def forward(
        self,
        stock_ts_features,
        stock_cs_features,
        market_state_features,
        stock_factor_basis,
        stock_industry_ids,
        stock_fund_features=None,
    ):
        # Encode Market Regime
        regime_embedding = self.regime_encoder(
            market_state_features
        )  # [N, T, d_regime]
        regime_current = regime_embedding[:, -1, :]  # [N, d_regime]

        # Intra-Stock Temporal Modeling (Daily)
        stock_temporal_embeds = self.data_embedding(stock_ts_features)
        stock_temporal_states = self.temporal_layers(stock_temporal_embeds)
        stock_temporal_features = self.temporal_attn(
            stock_temporal_states, regime_current, stock_cs_features
        )

        # Feature Fusion
        stock_cs_features = self.cs_film(stock_cs_features, regime_current)
        fused_states = self.fusion_block(
            stock_temporal_features,
            stock_cs_features,
        )

        if self.use_factor_decomposition:
            # Separate industry means from within-industry style effects.
            common, _ = self._decompose_by_factors(fused_states, stock_factor_basis)
            industry_states = self._industry_mean(
                fused_states, stock_industry_ids[:, 0]
            )
            industry_scores = self.industry_prediction_head(industry_states)
            style_scores = self.style_prediction_head(common - industry_states)

        # Inter-Stock Attention
        spatial_states = self.spatial_encoder(fused_states)
        predictions = torch.cat(
            [head(spatial_states) for head in self.prediction_heads], dim=-1
        )
        if not self.use_factor_decomposition:
            return predictions

        _, specific_scores = self._decompose_by_factors(predictions, stock_factor_basis)
        return industry_scores + style_scores + specific_scores
