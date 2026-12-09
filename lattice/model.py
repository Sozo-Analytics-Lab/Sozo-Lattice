"""Lattice v1.2 material encoder: GATv2 over periodic repeat-unit graphs, multi-task heads.

Edges are used exactly as `polymer.periodic_graph` builds them: no coalescing (vinyl units keep their
parallel periodic edge) and no extra self-loops beyond the periodic ones (PREREGISTRATION.md, G1 log).
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.aggr import AttentionalAggregation, MeanAggregation

from .polymer import ATOM_DIM, BOND_DIM


class LatticeEncoder(nn.Module):
    def __init__(self, n_targets: int, hidden: int = 256, heads: int = 4, layers: int = 4,
                 dropout: float = 0.1, embed: int = 512):
        super().__init__()
        self.inp = nn.Linear(ATOM_DIM, hidden)
        self.convs = nn.ModuleList(
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=BOND_DIM, add_self_loops=False,
                      dropout=0.0) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.att = AttentionalAggregation(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)))
        self.mean = MeanAggregation()
        self.embed = nn.Sequential(nn.Linear(2 * hidden, embed), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(embed, embed // 2), nn.SiLU(), nn.Dropout(dropout),
                                  nn.Linear(embed // 2, n_targets))

    def embedding(self, data) -> torch.Tensor:
        h = self.inp(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(torch.nn.functional.silu(norm(conv(h, data.edge_index, data.edge_attr))))
        pooled = torch.cat([self.att(h, data.batch), self.mean(h, data.batch)], dim=-1)
        return self.embed(pooled)            # the 512-d Sozo embedding

    def forward(self, data) -> torch.Tensor:
        return self.head(self.embedding(data))
