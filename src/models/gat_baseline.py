import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    """
    Bộ mã hóa GAT 2 lớp (theo Veličković et al., 2018):
    - Tầng 1: 4 attention heads × 16 chiều (concat=True -> 64 chiều) + ELU + Dropout.
    - Tầng 2: 1 attention head × 64 chiều (concat=False -> 64 chiều).
    Giữ nguyên chiều biểu diễn ẩn và đầu ra (64 chiều) như GCN baseline và GraphSAGE.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        heads: int = 4,
        out_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.conv2 = GATConv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GATLinkPrediction(nn.Module):
    """Mô hình GAT cơ sở + Dot Product Decoder (tương đương GCN baseline và GraphSAGE)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        heads: int = 4,
        out_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = GATEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            heads=heads,
            out_channels=out_channels,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src = edge_label_index[0]
        dst = edge_label_index[1]
        return (z[src] * z[dst]).sum(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index)

