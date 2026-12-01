"""Four edge-classification GNNs ported from ECS1.ipynb cells 42–45.

The notebook's custom endpoint-graph architecture is retained. The grouped
attention softmax uses scatter_reduce_ instead of a Python loop over nodes; it
computes the same destination-wise softmax while scaling to larger uploads.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _aggregate(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    total = torch.zeros_like(x)
    count = x.new_zeros((x.size(0), 1))
    if dst.numel():
        total.index_add_(0, dst, x[src])
        count.index_add_(0, dst, x.new_ones((dst.numel(), 1)))
    return total / count.clamp(min=1)


def _grouped_softmax(scores: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    if not dst.numel():
        return scores
    maxima = scores.new_full((n,), -torch.inf)
    maxima.scatter_reduce_(0, dst, scores, reduce="amax", include_self=True)
    exps = torch.exp(scores - maxima[dst])
    denom = scores.new_zeros((n,))
    denom.index_add_(0, dst, exps)
    return exps / denom[dst].clamp_min(torch.finfo(exps.dtype).tiny)


class GraphSAGE(nn.Module):
    def __init__(self, node_features: int, edge_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.node_layer1 = nn.Linear(node_features * 2, hidden_dim)
        self.node_layer2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2 + edge_features, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))

    def encode(self, x, edge_index):
        x = F.relu(self.node_layer1(torch.cat([x, _aggregate(x, edge_index)], dim=1)))
        return F.relu(self.node_layer2(torch.cat([x, _aggregate(x, edge_index)], dim=1)))

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index)
        src, dst = edge_index
        return self.classifier(torch.cat([h[src], h[dst], edge_attr], dim=1))


class GAT(nn.Module):
    def __init__(self, node_features: int, edge_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.projection = nn.Linear(node_features, hidden_dim)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2 + edge_features, hidden_dim), nn.ELU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))

    def encode(self, x, edge_index):
        src, dst = edge_index
        h = F.elu(self.projection(x))
        scores = F.leaky_relu(self.attention(torch.cat([h[src], h[dst]], dim=1))).squeeze(1)
        weights = _grouped_softmax(scores, dst, x.size(0))
        aggregated = torch.zeros_like(h)
        if dst.numel():
            aggregated.index_add_(0, dst, weights.unsqueeze(1) * h[src])
        return F.elu(h + aggregated)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index)
        src, dst = edge_index
        return self.classifier(torch.cat([h[src], h[dst], edge_attr], dim=1))


class EdgeGraphSAGE(nn.Module):
    def __init__(self, node_features: int, edge_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.node_projection = nn.Linear(node_features, hidden_dim)
        self.message_layer = nn.Linear(hidden_dim + edge_features, hidden_dim)
        self.update_layer = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2 + edge_features, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))

    def encode(self, x, edge_index, edge_attr):
        src, dst = edge_index
        h = F.relu(self.node_projection(x))
        messages = F.relu(self.message_layer(torch.cat([h[src], edge_attr], dim=1)))
        aggregated = torch.zeros_like(h)
        counts = h.new_zeros((h.size(0), 1))
        if dst.numel():
            aggregated.index_add_(0, dst, messages)
            counts.index_add_(0, dst, h.new_ones((dst.numel(), 1)))
        aggregated = aggregated / counts.clamp(min=1)
        return F.relu(self.update_layer(torch.cat([h, aggregated], dim=1)))

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index, edge_attr)
        src, dst = edge_index
        return self.classifier(torch.cat([h[src], h[dst], edge_attr], dim=1))


class EdgeGAT(nn.Module):
    def __init__(self, node_features: int, edge_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.projection = nn.Linear(node_features, hidden_dim)
        self.attention = nn.Linear(hidden_dim * 2 + edge_features, 1)
        self.message = nn.Linear(hidden_dim + edge_features, hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2 + edge_features, hidden_dim), nn.ELU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))

    def encode(self, x, edge_index, edge_attr):
        src, dst = edge_index
        h = F.elu(self.projection(x))
        scores = F.leaky_relu(self.attention(torch.cat([h[src], h[dst], edge_attr], dim=1))).squeeze(1)
        weights = _grouped_softmax(scores, dst, x.size(0))
        messages = F.elu(self.message(torch.cat([h[src], edge_attr], dim=1)))
        aggregated = torch.zeros_like(h)
        if dst.numel():
            aggregated.index_add_(0, dst, weights.unsqueeze(1) * messages)
        return F.elu(h + aggregated)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index, edge_attr)
        src, dst = edge_index
        return self.classifier(torch.cat([h[src], h[dst], edge_attr], dim=1))


MODEL_TYPES = {"GraphSAGE": GraphSAGE, "GAT": GAT, "Edge-GraphSAGE": EdgeGraphSAGE, "Edge-GAT": EdgeGAT}
