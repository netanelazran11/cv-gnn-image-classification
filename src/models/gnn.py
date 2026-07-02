"""
GNN models for superpixel-graph image classification.

Each input image is pre-converted to a graph where:
  - Nodes   = SLIC superpixels (node features: mean RGB + centroid XY)
  - Edges   = RAG adjacency (optionally with k-NN fallback)

Three architectures are provided:
  - GCN      : Kipf & Welling (2017) spectral convolution
  - GAT      : Veličković et al. (2018) attention-based aggregation
  - GraphSAGE: Hamilton et al. (2017) inductive neighborhood sampling
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import (
    GCNConv,
    GATConv,
    SAGEConv,
    global_mean_pool,
    global_max_pool,
    global_add_pool,
)


# ---------------------------------------------------------------------------
# Shared MLP helper
# ---------------------------------------------------------------------------

def mlp(dims: list[int], dropout: float = 0.0) -> nn.Sequential:
    """Build a stack of Linear → BN → ReLU layers."""
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Graph Convolutional Network (GCN)
# ---------------------------------------------------------------------------

class GCN(nn.Module):
    """
    Stacked GCN layers with residual connections between layers of equal width.

    Args:
        in_features : node feature dimension (default 5: R,G,B,cx,cy)
        hidden_dim  : width of hidden layers
        num_layers  : number of GCNConv layers
        num_classes : output classes
        dropout     : dropout probability between layers
        pool        : global pooling {'mean', 'max', 'add'}
    """

    def __init__(
        self,
        in_features: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_classes: int = 10,
        dropout: float = 0.3,
        pool: str = "mean",
    ):
        super().__init__()
        self.dropout = dropout

        dims = [in_features] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1]) for i in range(num_layers)]
        )
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)]
        )

        self._pool = {"mean": global_mean_pool, "max": global_max_pool, "add": global_add_pool}[pool]
        self.classifier = mlp([hidden_dim, hidden_dim // 2, num_classes])

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            residual = x if x.shape[-1] == conv.out_channels else None
            x = F.relu(bn(conv(x, edge_index)))
            if residual is not None:
                x = x + residual
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self._pool(x, batch)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Graph Attention Network (GAT)
# ---------------------------------------------------------------------------

class GAT(nn.Module):
    """
    Multi-head GAT with concatenation on hidden layers and averaging on the
    last layer (standard formulation from Veličković et al., 2018).

    Args:
        in_features : input node feature dim
        hidden_dim  : per-head hidden dimension
        num_layers  : number of GATConv layers
        heads       : number of attention heads
        num_classes : output classes
        dropout     : dropout on attention coefficients
        pool        : global pooling mode
    """

    def __init__(
        self,
        in_features: int = 5,
        hidden_dim: int = 32,
        num_layers: int = 3,
        heads: int = 4,
        num_classes: int = 10,
        dropout: float = 0.3,
        pool: str = "mean",
    ):
        super().__init__()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_dim = in_features
        for i in range(num_layers):
            is_last = i == num_layers - 1
            out_dim = num_classes if is_last else hidden_dim
            n_heads = 1 if is_last else heads
            concat = not is_last

            self.convs.append(
                GATConv(in_dim, out_dim, heads=n_heads, concat=concat, dropout=dropout)
            )
            feat_out = out_dim * n_heads if concat else out_dim
            if not is_last:
                self.bns.append(nn.BatchNorm1d(feat_out))
            in_dim = feat_out

        self._pool = {"mean": global_mean_pool, "max": global_max_pool, "add": global_add_pool}[pool]

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.bns):
                x = F.elu(self.bns[i](x))
                x = F.dropout(x, p=self.dropout, training=self.training)
        return self._pool(x, batch)


# ---------------------------------------------------------------------------
# GraphSAGE
# ---------------------------------------------------------------------------

class GraphSAGE(nn.Module):
    """
    Inductive GraphSAGE with mean aggregation and a JK (jumping knowledge)
    concatenation readout across all layers.

    Args:
        in_features : input node feature dim
        hidden_dim  : hidden layer width
        num_layers  : number of SAGEConv layers
        num_classes : output classes
        dropout     : dropout between layers
        jk          : enable jumping knowledge readout
        pool        : global pooling mode
    """

    def __init__(
        self,
        in_features: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_classes: int = 10,
        dropout: float = 0.3,
        jk: bool = True,
        pool: str = "mean",
    ):
        super().__init__()
        self.dropout = dropout
        self.jk = jk

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_dim = in_features
        for _ in range(num_layers):
            self.convs.append(SAGEConv(in_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_dim = hidden_dim

        readout_dim = hidden_dim * num_layers if jk else hidden_dim
        self._pool = {"mean": global_mean_pool, "max": global_max_pool, "add": global_add_pool}[pool]
        self.classifier = mlp([readout_dim, readout_dim // 2, num_classes])

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        layer_outs: list[Tensor] = []
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outs.append(x)

        if self.jk:
            x = torch.cat(layer_outs, dim=-1)

        x = self._pool(x, batch)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_gnn(name: str, **kwargs) -> nn.Module:
    """Return a GNN model by name.  name ∈ {'gcn', 'gat', 'sage'}."""
    registry = {"gcn": GCN, "gat": GAT, "sage": GraphSAGE}
    if name not in registry:
        raise ValueError(f"Unknown GNN: '{name}'. Choose from: {list(registry)}")
    return registry[name](**kwargs)
