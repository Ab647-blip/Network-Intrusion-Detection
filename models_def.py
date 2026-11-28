import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class EGraphSAGELayer(MessagePassing):
    def __init__(self, in_dim, edge_dim, out_dim):
        super().__init__(aggr="mean")
        self.lin = nn.Linear(in_dim + in_dim + edge_dim, out_dim)

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        return torch.cat([x_j, edge_attr], dim=-1)

    def update(self, aggr_out, x):
        return F.relu(self.lin(torch.cat([x, aggr_out], dim=-1)))


class EGraphSAGE(nn.Module):
    def __init__(self, edge_dim, num_classes, hidden=128, node_dim=8, dropout=0.2):
        super().__init__()
        self.node_dim = node_dim
        self.conv1 = EGraphSAGELayer(node_dim, edge_dim, hidden)
        self.conv2 = EGraphSAGELayer(hidden, edge_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + edge_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, data):
        ei, ea = data.edge_index, data.edge_attr
        x = torch.ones(data.num_nodes, self.node_dim, device=ei.device)
        ei_mp = torch.cat([ei, ei.flip(0)], dim=1)
        ea_mp = torch.cat([ea, ea], dim=0)
        h = self.conv1(x, ei_mp, ea_mp)
        h = self.drop(h)
        h = self.conv2(h, ei_mp, ea_mp)
        return self.head(torch.cat([h[ei[0]], h[ei[1]], ea], dim=-1))