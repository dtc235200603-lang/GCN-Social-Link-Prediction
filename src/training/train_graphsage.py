import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Bảo đảm import được module trong src/ khi chạy trực tiếp từ bất kỳ thư mục nào
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.graphsage_baseline import GraphSAGELinkPrediction


def set_seed(seed: int = 42) -> None:
    """Cố định đồng thời seed cho Python, NumPy và PyTorch để tái lập kết quả 100%."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_label_index: torch.Tensor,
    edge_label: torch.Tensor,
) -> dict:
    """Đánh giá mô hình trên một tập (Validation hoặc Test) không tính gradient."""
    model.eval()
    logits = model(x, edge_index, edge_label_index)
    probs = torch.sigmoid(logits).cpu().numpy()
    y_true = edge_label.cpu().numpy().astype(int)
    y_pred = (probs >= 0.5).astype(int)

    return {
        "auc": roc_auc_score(y_true, probs),
        "ap": average_precision_score(y_true, probs),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred),
    }


def main():
    seed = 42
    hidden_channels = 64
    out_channels = 64
    dropout = 0.3
    normalize = True
    lr = 0.01
    weight_decay = 5e-4
    max_epochs = 200
    patience = 20

    split_path = PROJECT_ROOT / "data" / "splits" / "cora_split_seed42.pt"
    ckpt_path = PROJECT_ROOT / "models" / "best_graphsage_baseline.pt"
    output_csv = PROJECT_ROOT / "results" / "tables" / "graphsage_cora_results.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version : {torch.__version__}")
    print(f"Device đang dùng: {device}")

    # 1. Nạp dữ liệu đã khóa cứng (cùng 100% bộ chia với GCN baseline và Heuristic)
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    x = split_data["x"].to(device)

    train_edge_index = split_data["train"]["edge_index"].to(device)
    train_edge_label_index = split_data["train"]["edge_label_index"].to(device)
    train_edge_label = split_data["train"]["edge_label"].float().to(device)

    val_edge_index = split_data["val"]["edge_index"].to(device)
    val_edge_label_index = split_data["val"]["edge_label_index"].to(device)
    val_edge_label = split_data["val"]["edge_label"]

    test_edge_index = split_data["test"]["edge_index"].to(device)
    test_edge_label_index = split_data["test"]["edge_label_index"].to(device)
    test_edge_label = split_data["test"]["edge_label"]

    print("\n===== KIỂM TRA DỮ LIỆU ĐẦU VÀO =====")
    print(f"x shape         : {tuple(x.shape)}")
    print(f"train edge_index: {tuple(train_edge_index.shape)} | labels: {tuple(train_edge_label.shape)}")
    print(f"val   edge_index: {tuple(val_edge_index.shape)} | labels: {tuple(val_edge_label.shape)}")
    print(f"test  edge_index: {tuple(test_edge_index.shape)} | labels: {tuple(test_edge_label.shape)}")

    # 2. Cố định seed và khởi tạo GraphSAGE (chuẩn hóa L2 theo bài báo gốc)
    set_seed(seed)
    model = GraphSAGELinkPrediction(
        in_channels=x.size(1),
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        dropout=dropout,
        normalize=normalize,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nMô hình         : GraphSAGELinkPrediction (2 lớp SAGEConv, mean aggr, normalize={normalize})")
    print(f"Số tham số      : {total_params} | lr={lr} | weight_decay={weight_decay}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    # 3. Huấn luyện kèm Early Stopping theo Val AUC (giống hệt quy trình GCN baseline)
    best_val_auc = -1.0
    best_val_ap = -1.0
    best_epoch = 0
    patience_counter = 0
    stop_epoch = max_epochs

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print("\n===== BẮT ĐẦU HUẤN LUYỆN GRAPHSAGE (EARLY STOPPING) =====")
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(x, train_edge_index, train_edge_label_index)
        loss = criterion(logits, train_edge_label)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate_split(model, x, val_edge_index, val_edge_label_index, val_edge_label)
        val_auc = val_metrics["auc"]
        val_ap = val_metrics["ap"]

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_ap = val_ap
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch: {epoch:03d} | Loss: {loss.item():.4f} | "
                f"Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f} | "
                f"Patience: {patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            stop_epoch = epoch
            print(f"\nEarly Stopping tại epoch {epoch}")
            break

    train_time = time.perf_counter() - start_time
    print(f"Best Epoch: {best_epoch} | Best Val AUC: {best_val_auc:.4f} | Best Val AP: {best_val_ap:.4f}")
    print(f"Thời gian huấn luyện: {train_time:.2f} giây")
    print(f"Đã lưu checkpoint tại: {ckpt_path}")

    # 4. Nạp lại trọng số tốt nhất và đánh giá trên tập Test độc lập
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_metrics = evaluate_split(model, x, test_edge_index, test_edge_label_index, test_edge_label)

    print("\n===== KẾT QUẢ GRAPHSAGE TRÊN TẬP TEST CORA =====")
    print(f"Test AUC-ROC   : {test_metrics['auc']:.4f}")
    print(f"Test AP        : {test_metrics['ap']:.4f}")
    print(f"Test Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"Test Precision : {test_metrics['precision']:.4f}")
    print(f"Test Recall    : {test_metrics['recall']:.4f}")
    print(f"Test F1-score  : {test_metrics['f1']:.4f}")
    print("\nConfusion Matrix:")
    print(test_metrics["cm"])

    # 5. Lưu kết quả vào results/tables/
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "dataset", "split", "params", "best_epoch", "stop_epoch",
            "val_auc", "val_ap", "test_auc", "test_ap",
            "test_accuracy", "test_precision", "test_recall", "test_f1",
        ])
        writer.writerow([
            "GraphSAGE", "Cora", "test (seed=42)", total_params, best_epoch, stop_epoch,
            f"{best_val_auc:.4f}", f"{best_val_ap:.4f}",
            f"{test_metrics['auc']:.4f}", f"{test_metrics['ap']:.4f}",
            f"{test_metrics['accuracy']:.4f}", f"{test_metrics['precision']:.4f}",
            f"{test_metrics['recall']:.4f}", f"{test_metrics['f1']:.4f}",
        ])

    print(f"\nĐã lưu bảng kết quả tại: {output_csv}")


if __name__ == "__main__":
    main()

