"""
Scale-invariant neural architectures for Line-Graph AC cascade switching:
  1. LineGraphGAT (Primary): Encoder MLP -> stacked GATv2Conv (with edge_dim) + norm + residual -> multi-task heads.
  2. LineGraphGCN (Baseline): Stacked GCNConv without attention.
  3. PerLineMLP  (Baseline): Node-wise MLP with zero message passing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GINEConv, GraphNorm


class MultiTaskHeads(nn.Module):
    """Shared projection + classification (no_collapse, mitigated) & regression (delta_shed, v_margin) heads."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_no_collapse = nn.Linear(hidden_dim, 1)
        self.head_mitigated = nn.Linear(hidden_dim, 1)
        self.head_delta_shed = nn.Linear(hidden_dim, 1)
        self.head_v_margin = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.proj(h)
        return {
            "logit_no_collapse": self.head_no_collapse(z).squeeze(-1),
            "logit_mitigated": self.head_mitigated(z).squeeze(-1),
            "pred_delta_shed": self.head_delta_shed(z).squeeze(-1),
            "pred_v_margin": self.head_v_margin(z).squeeze(-1),
        }


class PerLineMLP(nn.Module):
    """Baseline 1: Node-only MLP (zero message passing)."""

    def __init__(self, in_dim: int = 25, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)])
        self.net = nn.Sequential(*layers)
        self.heads = MultiTaskHeads(hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, edge_index=None, edge_attr=None, batch=None) -> dict[str, torch.Tensor]:
        return self.heads(self.net(x))


class LineGraphGCN(nn.Module):
    """Baseline 2: Uniform-aggregation GCN without edge attention."""

    def __init__(self, in_dim: int = 25, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.input_skip = nn.Linear(in_dim, hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr=None, batch=None) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index)
            h_next = norm(h_next)
            h_next = F.gelu(h_next)
            h = h + self.dropout(h_next)
        return self.heads(h + self.input_skip(x))


class LineGraphGINE(nn.Module):
    """Edge-conditioned GINEConv with optional GraphNorm and input skip connection."""

    def __init__(
        self,
        in_dim: int = 25,
        edge_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.15,
        norm_type: str = "layer",
    ):
        super().__init__()
        self.norm_type = norm_type
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GINEConv(
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)),
                train_eps=True,
            )
            for _ in range(num_layers)
        ])
        if norm_type == "graph":
            self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.input_skip = nn.Linear(in_dim, hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        e_emb = self.edge_enc(edge_attr) if edge_attr is not None else None
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index, edge_attr=e_emb)
            h_next = norm(h_next, batch=batch) if self.norm_type == "graph" else norm(h_next)
            h_next = F.gelu(h_next)
            h = h + self.dropout(h_next)
        return self.heads(h + self.input_skip(x))


class LineGraphGAT(nn.Module):
    """Primary Model: Scale-invariant Line-Graph GATv2 with shared-bus edge features."""

    def __init__(
        self,
        in_dim: int = 25,
        edge_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.15,
        norm_type: str = "layer",
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.norm_type = norm_type
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.convs = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                edge_dim=edge_dim,
                dropout=dropout,
                add_self_loops=True,
                share_weights=False,
            )
            for _ in range(num_layers)
        ])
        if norm_type == "graph":
            self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.input_skip = nn.Linear(in_dim, hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index, edge_attr=edge_attr)
            if self.norm_type == "graph":
                h_next = norm(h_next, batch=batch)
            else:
                h_next = norm(h_next)
            h_next = F.gelu(h_next)
            h = h + self.dropout(h_next)
        return self.heads(h + self.input_skip(x))


class LineGraphGINE(nn.Module):
    """Edge-conditioned GINEConv with optional GraphNorm and input skip connection."""

    def __init__(
        self,
        in_dim: int = 25,
        edge_dim: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.15,
        norm_type: str = "layer",
    ):
        super().__init__()
        self.norm_type = norm_type
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GINEConv(
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)),
                train_eps=True,
            )
            for _ in range(num_layers)
        ])
        if norm_type == "graph":
            self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.input_skip = nn.Linear(in_dim, hidden_dim)
        self.heads = MultiTaskHeads(hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        e_emb = self.edge_enc(edge_attr) if edge_attr is not None else None
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index, edge_attr=e_emb)
            h_next = norm(h_next, batch=batch) if self.norm_type == "graph" else norm(h_next)
            h_next = F.gelu(h_next)
            h = h + self.dropout(h_next)
        return self.heads(h + self.input_skip(x))
