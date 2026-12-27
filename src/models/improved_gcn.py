import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class AdaptiveEdgeWeight(nn.Module):
    """
    Khối 1: Học trọng số cạnh thích nghi đối xứng w(u, v) ∈ (0.5, 1.5)
    từ tương tác đặc trưng của hai nút đầu cạnh (u, v).
    Giữ tính đối xứng cho đồ thị vô hướng và luôn dương để tương thích với GCNConv.
    """

    def __init__(self, hidden_channels: int, edge_hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_channels * 2, edge_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(edge_hidden, 1),
        )
        # Khởi tạo lớp cuối về 0 để tại epoch đầu w(u, v) = 0.5 + sigmoid(0) = 1.0 (như GCN gốc)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        hadamard = h[src] * h[dst]
        abs_diff = torch.abs(h[src] - h[dst])
        edge_feat = torch.cat([hadamard, abs_diff], dim=-1)
        logits = self.net(edge_feat).squeeze(-1)
        return 0.5 + torch.sigmoid(logits)


class ImprovedGCNEncoder(nn.Module):
    """
    Bộ mã hóa GCN cải tiến gồm:
    - Chiếu đặc trưng đầu vào (1433 -> 64) tạo biểu diễn 0-hop h0.
    - 2 lớp GCNConv (64 -> 64) tích hợp trọng số cạnh thích nghi (Khối 1).
    - Tổng hợp biểu diễn đa tầng h0, h1, h2 với trọng số học được + LayerNorm (Khối 2).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        use_adaptive_weight: bool = True,
        use_multilayer: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_adaptive_weight = use_adaptive_weight
        self.use_multilayer = use_multilayer

        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.norm0 = nn.LayerNorm(hidden_channels)

        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels)

        if self.use_adaptive_weight:
            self.edge_weight1 = AdaptiveEdgeWeight(hidden_channels, edge_hidden=32, dropout=dropout)
            self.edge_weight2 = AdaptiveEdgeWeight(hidden_channels, edge_hidden=32, dropout=dropout)

        if self.use_multilayer:
            if hidden_channels != out_channels:
                raise ValueError("Khi bật use_multilayer, hidden_channels cần bằng out_channels.")
            self.layer_logits = nn.Parameter(torch.zeros(3))

    def get_layer_weights(self) -> torch.Tensor | None:
        if not self.use_multilayer:
            return None
        return torch.softmax(self.layer_logits, dim=0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_edge_weights: bool = False,
    ):
        # Tầng 0 (0-hop): thuộc tính gốc của chính nút
        h0 = F.dropout(x, p=self.dropout, training=self.training)
        h0 = self.input_proj(h0)
        h0 = F.relu(h0)
        h0 = self.norm0(h0)

        # Tầng 1 (1-hop): GCNConv + trọng số cạnh thích nghi
        w1 = self.edge_weight1(h0, edge_index) if self.use_adaptive_weight else None
        h1 = self.conv1(h0, edge_index, edge_weight=w1)
        h1 = F.relu(h1)
        h1 = self.norm1(h1)

        # Tầng 2 (2-hop): GCNConv + trọng số cạnh thích nghi
        h1_drop = F.dropout(h1, p=self.dropout, training=self.training)
        w2 = self.edge_weight2(h1_drop, edge_index) if self.use_adaptive_weight else None
        h2 = self.conv2(h1_drop, edge_index, edge_weight=w2)
        h2 = self.norm2(h2)

        # Khối 2: Tổng hợp biểu diễn đa tầng (0-hop, 1-hop, 2-hop)
        if self.use_multilayer:
            alpha = torch.softmax(self.layer_logits, dim=0)
            z = alpha[0] * h0 + alpha[1] * h1 + alpha[2] * h2
        else:
            z = h2

        if return_edge_weights:
            return z, (w1, w2)
        return z


class ImprovedGCNLinkPrediction(nn.Module):
    """
    Mô hình GCN cải tiến cho bài toán dự đoán liên kết (Link Prediction):
    - Khối 1: Trọng số cạnh thích nghi đối xứng (use_adaptive_weight).
    - Khối 2: Tổng hợp biểu diễn đa tầng 0/1/2-hop + LayerNorm (use_multilayer).
    - Khối 3: Bộ giải mã phi tuyến Hadamard + |z_u - z_v| -> MLP (use_mlp_decoder)
              kết hợp đặc trưng cấu trúc cục bộ [log1p(CN), log1p(AA)] (use_local_struct).
    Các cờ boolean cho phép thực hiện Ablation Study trực tiếp trên cùng kiến trúc.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        struct_dim: int = 2,
        struct_dropout: float = 0.2,
        use_adaptive_weight: bool = True,
        use_multilayer: bool = True,
        use_mlp_decoder: bool = True,
        use_local_struct: bool = True,
    ):
        super().__init__()
        self.use_mlp_decoder = use_mlp_decoder
        self.use_local_struct = use_local_struct
        self.struct_dropout = struct_dropout

        self.encoder = ImprovedGCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            dropout=dropout,
            use_adaptive_weight=use_adaptive_weight,
            use_multilayer=use_multilayer,
        )

        if self.use_mlp_decoder:
            decoder_in_dim = out_channels * 2 + (struct_dim if self.use_local_struct else 0)
            self.decoder_mlp = nn.Sequential(
                nn.Linear(decoder_in_dim, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, 1),
            )
        elif self.use_local_struct:
            self.struct_linear = nn.Linear(struct_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def decode(
        self,
        z: torch.Tensor,
        edge_label_index: torch.Tensor,
        local_struct_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        src, dst = edge_label_index[0], edge_label_index[1]
        hadamard = z[src] * z[dst]

        if self.use_mlp_decoder:
            abs_diff = torch.abs(z[src] - z[dst])
            pair_feat = torch.cat([hadamard, abs_diff], dim=-1)
            if self.use_local_struct:
                if local_struct_feats is None:
                    raise ValueError("Cần truyền local_struct_feats khi use_local_struct=True.")
                s_feat = F.dropout(local_struct_feats, p=self.struct_dropout, training=self.training)
                pair_feat = torch.cat([pair_feat, s_feat], dim=-1)
            return self.decoder_mlp(pair_feat).squeeze(-1)

        logits = hadamard.sum(dim=-1)
        if self.use_local_struct:
            if local_struct_feats is None:
                raise ValueError("Cần truyền local_struct_feats khi use_local_struct=True.")
            s_feat = F.dropout(local_struct_feats, p=self.struct_dropout, training=self.training)
            logits = logits + self.struct_linear(s_feat).squeeze(-1)
        return logits

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        local_struct_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index, local_struct_feats=local_struct_feats)

