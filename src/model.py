"""Graph attention network for CVT cluster -> track assignment."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    BIAS_DIM,
    EDGE_DIM,
    NODE_DIM,
    node_features,
    pair_bias_features,
    pair_edge_features,
)
from .track_features import TRACK_FEAT_DIM


class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(
        self, h: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # h: B,N,D   bias: B,N,N,H   mask: B,N
        b, n, _ = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, self.n_heads, self.dh)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3,B,H,N,dh
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        logits = logits + bias.permute(0, 3, 1, 2)  # B,H,N,N
        logits = logits.masked_fill(~mask[:, None, None, :], torch.finfo(logits.dtype).min)
        attn = self.drop(logits.softmax(dim=-1))
        msg = (attn @ v).transpose(1, 2).reshape(b, n, self.d_model)
        h = h + self.drop(self.out(msg))
        h = h + self.drop(self.ff(self.norm2(h)))
        return h * mask.unsqueeze(-1)


class ClusterGNN(nn.Module):
    """Node encoder + full-event graph attention + node/edge heads.

    The graph for each event is complete (all clusters may exchange messages),
    because a track that crosses BST and BMT cannot be found with a purely
    local kNN graph: the two detectors are at different radii and the hits of
    one track can be far apart in 3-D.  Attention is masked so that events of
    different sizes can be batched.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = dict(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        self.node_enc = nn.Sequential(
            nn.Linear(NODE_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.bias_mlp = nn.Sequential(
            nn.Linear(BIAS_DIM, 64),
            nn.GELU(),
            nn.Linear(64, n_heads),
        )
        self.blocks = nn.ModuleList(
            [AttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.node_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(4 * d_model + EDGE_DIM, 2 * d_model),
            nn.LayerNorm(2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        # Track-level head: pooled node embeddings + deterministic track shape
        # features -> log(p) and a charge logit.
        self.track_att = nn.Linear(d_model, 1)
        self.track_head = nn.Sequential(
            nn.Linear(3 * d_model + TRACK_FEAT_DIM, 2 * d_model),
            nn.LayerNorm(2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.bias_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        nn.init.normal_(self.node_head[-1].weight, std=0.02)
        nn.init.zeros_(self.node_head[-1].bias)
        nn.init.normal_(self.edge_head[-1].weight, std=0.02)
        nn.init.zeros_(self.edge_head[-1].bias)
        nn.init.normal_(self.track_att.weight, std=0.02)
        nn.init.zeros_(self.track_att.bias)
        nn.init.normal_(self.track_head[-1].weight, std=0.02)
        nn.init.zeros_(self.track_head[-1].bias)
        # Start with p ~ 1 GeV and charge probability 0.5.
        with torch.no_grad():
            self.track_head[-1].bias[0] = 0.0

    def encode(self, g: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.node_enc(node_features(g))
        h = h * mask.unsqueeze(-1)
        bias = self.bias_mlp(pair_bias_features(g))
        for block in self.blocks:
            h = block(h, bias, mask)
        return h

    def forward(self, g: torch.Tensor, mask: torch.Tensor):
        h = self.encode(g, mask)
        node_logits = self.node_head(h).squeeze(-1)
        return h, node_logits

    def edge_logits(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        batch_idx: torch.Tensor,
        i_idx: torch.Tensor,
        j_idx: torch.Tensor,
    ) -> torch.Tensor:
        ef = pair_edge_features(g, batch_idx, i_idx, j_idx)
        hi = h[batch_idx, i_idx]
        hj = h[batch_idx, j_idx]
        x = torch.cat([hi, hj, hi * hj, (hi - hj).abs(), ef], dim=-1)
        return self.edge_head(x).squeeze(-1)

    def track_predict(
        self,
        h: torch.Tensor,
        track_mask: torch.Tensor,
        track_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict momentum and charge for candidate tracks.

        h:          (B, N, D) node embeddings
        track_mask: (B, T, N) bool, which clusters belong to each track
        track_feat: (B, T, F) deterministic track-shape features

        Returns ``p`` (B,T) in GeV/c and the charge logit (B,T); charge is
        positive for logits > 0.
        """
        b, n, d = h.shape
        t = track_mask.shape[1]
        m = track_mask.to(h.dtype)
        denom = m.sum(dim=2).clamp_min(1.0)
        mean = (h.unsqueeze(1) * m.unsqueeze(-1)).sum(dim=2) / denom.unsqueeze(-1)

        hm = h.unsqueeze(1).expand(b, t, n, d)
        maxv = hm.masked_fill(~track_mask.unsqueeze(-1), -1e4).amax(dim=2)

        att_logits = self.track_att(h).squeeze(-1)  # B,N
        att_logits = att_logits.unsqueeze(1).masked_fill(
            ~track_mask, torch.finfo(h.dtype).min
        )
        att = att_logits.softmax(dim=-1)
        att_pool = (att.unsqueeze(-1) * h.unsqueeze(1)).sum(dim=2)

        x = torch.cat([mean, maxv, att_pool, track_feat], dim=-1)
        out = self.track_head(x)
        p = torch.exp(out[..., 0].clamp(-4.0, 4.0))
        return p, out[..., 1]
