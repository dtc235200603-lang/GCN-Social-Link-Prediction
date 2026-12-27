from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


class GCNEncoder(nn.Module):
    """Bộ mã hóa GCN 2 lớp giống hệt kiến trúc baseline đã huấn luyện trên Colab."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GCNLinkPrediction(nn.Module):
    """Mô hình GCN baseline + Dot Product Decoder."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.encoder = GCNEncoder(in_channels, hidden_channels, out_channels)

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


def main():
    # Xác định tự động thư mục gốc dự án (GCN-Social-Link-Prediction)
    project_root = Path(__file__).resolve().parents[2]
    split_path = project_root / "data" / "splits" / "cora_split_seed42.pt"
    ckpt_path = project_root / "models" / "best_gcn_baseline.pt"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version : {torch.__version__}")
    print(f"Device đang dùng: {device}")

    # 1. Nạp bộ chia dữ liệu cố định
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    x = split_data["x"].to(device)
    test_edge_index = split_data["test"]["edge_index"].to(device)
    test_edge_label_index = split_data["test"]["edge_label_index"].to(device)
    test_edge_label = split_data["test"]["edge_label"]

    print("\n===== KIỂM TRA KÍCH THƯỚC TENSOR =====")
    print(f"x shape               : {tuple(x.shape)}")
    print(f"test edge_index       : {tuple(test_edge_index.shape)}")
    print(f"test edge_label_index : {tuple(test_edge_label_index.shape)}")
    print(f"test edge_label       : {tuple(test_edge_label.shape)}")

    # 2. Khởi tạo mô hình và nạp trọng số từ checkpoint Colab
    model = GCNLinkPrediction(
        in_channels=x.size(1),
        hidden_channels=64,
        out_channels=64,
    ).to(device)

    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Số tham số mô hình    : {total_params}")

    # 3. Đánh giá trên tập Test (không bật gradient, không bật dropout)
    model.eval()
    with torch.no_grad():
        logits = model(x, test_edge_index, test_edge_label_index)
        probs = torch.sigmoid(logits).cpu().numpy()

    y_true = test_edge_label.cpu().numpy()
    y_pred = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y_true, probs)
    ap = average_precision_score(y_true, probs)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n===== KẾT QUẢ KIỂM CHỨNG GCN BASELINE TRÊN WINDOWS =====")
    print(f"Test AUC-ROC   : {auc:.4f}")
    print(f"Test AP        : {ap:.4f}")
    print(f"Test Accuracy  : {acc:.4f}")
    print(f"Test Precision : {prec:.4f}")
    print(f"Test Recall    : {rec:.4f}")
    print(f"Test F1-score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()