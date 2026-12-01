"""Flow-node GNNs ported from ECS5.ipynb cells 52–54.

Each record is a node. Consecutive flows sharing an IP are linked in both
directions as in the notebook's efficient graph builder. Edge attributes are
the notebook's one-valued connection signal.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, num_classes: int = 2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.conv2(x, data.edge_index))
        return self.classifier(x)


class GAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, num_classes: int = 2):
        super().__init__()
        self.conv1 = GATConv(in_channels, 4, heads=4)
        self.conv2 = GATConv(16, hidden_channels, heads=1)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x = F.elu(self.conv1(data.x, data.edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.elu(self.conv2(x, data.edge_index))
        return self.classifier(x)


class EdgeGraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, num_classes: int = 2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels + 1, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        edge_signal = data.x.new_zeros((data.num_nodes, 1))
        if data.edge_index.numel():
            edge_signal.index_add_(0, data.edge_index[1], data.edge_attr)
            degree = torch.bincount(data.edge_index[1], minlength=data.num_nodes).to(data.x.dtype).clamp(min=1).unsqueeze(1)
            edge_signal = edge_signal / degree
        x = torch.cat([data.x, edge_signal], dim=1)
        x = F.relu(self.conv1(x, data.edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.conv2(x, data.edge_index))
        return self.classifier(x)


class EdgeGAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, num_classes: int = 2):
        super().__init__()
        self.conv1 = GATConv(in_channels, 4, heads=4, edge_dim=1)
        self.conv2 = GATConv(16, hidden_channels, heads=1, edge_dim=1)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x = F.elu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.elu(self.conv2(x, data.edge_index, data.edge_attr))
        return self.classifier(x)


MODEL_TYPES = {"GraphSAGE": GraphSAGE, "GAT": GAT, "Edge-GraphSAGE": EdgeGraphSAGE, "Edge-GAT": EdgeGAT}
