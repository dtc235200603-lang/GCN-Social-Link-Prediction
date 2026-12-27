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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.improved_gcn import ImprovedGCNLinkPrediction
from src.utils.graph_features import (
    build_adjacency_sets,
    check_no_leakage,
    compute_local_structural_features,
)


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
    local_struct_feats: torch.Tensor | None = None,
) -> dict:
    """Đánh giá mô hình trên một tập (Validation hoặc Test) không tính gradient."""
    model.eval()
    logits = model(x, edge_index, edge_label_index, local_struct_feats=local_struct_feats)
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
    struct_dropout = 0.2
    lr = 0.005
    weight_decay = 5e-4
    max_epochs = 200
    patience = 20

    split_path = PROJECT_ROOT / "data" / "splits" / "cora_split_seed42.pt"
    ckpt_path = PROJECT_ROOT / "models" / "best_improved_gcn.pt"
    output_csv = PROJECT_ROOT / "results" / "tables" / "improved_gcn_cora_results.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version : {torch.__version__}")
    print(f"Device đang dùng: {device}")

    # 1. Nạp đúng bộ chia cố định đã khóa cứng
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])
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

    # 2. Kiểm tra chống Data Leakage trên Val và Test
    val_neighbors = build_adjacency_sets(split_data["val"]["edge_index"], num_nodes)
    test_neighbors = build_adjacency_sets(split_data["test"]["edge_index"], num_nodes)
    val_leak = check_no_leakage(val_neighbors, split_data["val"]["edge_label_index"], val_edge_label)
    test_leak = check_no_leakage(test_neighbors, split_data["test"]["edge_label_index"], test_edge_label)
    print("\n===== KIỂM TRA DỮ LIỆU & CHỐNG DATA LEAKAGE =====")
    print(f"x shape               : {tuple(x.shape)}")
    print(f"Data Leakage (Val)    : {val_leak}")
    print(f"Data Leakage (Test)   : {test_leak}")
    if val_leak > 0 or test_leak > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE! val_leak={val_leak}, test_leak={test_leak}")

    # 3. Tính đặc trưng cấu trúc cục bộ [log1p(CN), log1p(AA)] riêng biệt cho từng tập
    t_feat = time.perf_counter()
    train_struct = compute_local_structural_features(
        split_data["train"]["edge_index"], split_data["train"]["edge_label_index"], num_nodes
    ).to(device)
    val_struct = compute_local_structural_features(
        split_data["val"]["edge_index"], split_data["val"]["edge_label_index"], num_nodes
    ).to(device)
    test_struct = compute_local_structural_features(
        split_data["test"]["edge_index"], split_data["test"]["edge_label_index"], num_nodes
    ).to(device)
    print(
        f"Đặc trưng cục bộ      : train={tuple(train_struct.shape)}, "
        f"val={tuple(val_struct.shape)}, test={tuple(test_struct.shape)} "
        f"({time.perf_counter() - t_feat:.3f}s)"
    )

    # 4. Cố định seed và khởi tạo Improved GCN (đầy đủ 3 khối cải tiến)
    set_seed(seed)
    model = ImprovedGCNLinkPrediction(
        in_channels=x.size(1),
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        dropout=dropout,
        struct_dim=2,
        struct_dropout=struct_dropout,
        use_adaptive_weight=True,
        use_multilayer=True,
        use_mlp_decoder=True,
        use_local_struct=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print("\nMô hình         : ImprovedGCNLinkPrediction (Adaptive Weight + Multi-Layer + Hadamard-MLP + CN/AA)")
    print(f"Số tham số      : {total_params} | lr={lr} | weight_decay={weight_decay}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    # 5. Huấn luyện kèm Early Stopping theo Val AUC
    best_val_auc = -1.0
    best_val_ap = -1.0
    best_epoch = 0
    patience_counter = 0
    stop_epoch = max_epochs

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print("\n===== BẮT ĐẦU HUẤN LUYỆN IMPROVED GCN (EARLY STOPPING) =====")
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(x, train_edge_index, train_edge_label_index, local_struct_feats=train_struct)
        loss = criterion(logits, train_edge_label)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate_split(
            model, x, val_edge_index, val_edge_label_index, val_edge_label, local_struct_feats=val_struct
        )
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

    # 6. Nạp lại trọng số tốt nhất và đánh giá trên tập Test độc lập
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_metrics = evaluate_split(
        model, x, test_edge_index, test_edge_label_index, test_edge_label, local_struct_feats=test_struct
    )

    # Phân tích thông số nội tại học được (trọng số đa tầng + trọng số cạnh thích nghi)
    model.eval()
    with torch.no_grad():
        layer_w = model.encoder.get_layer_weights().cpu().numpy()
        _, (w1, w2) = model.encoder(x, test_edge_index, return_edge_weights=True)

    print("\n===== PHÂN TÍCH THÀNH PHẦN HỌC ĐƯỢC =====")
    print(f"Trọng số đa tầng (0-hop / 1-hop / 2-hop): {layer_w[0]:.4f} / {layer_w[1]:.4f} / {layer_w[2]:.4f}")
    print(f"Trọng số cạnh thích nghi tầng 1         : min={w1.min():.4f}, mean={w1.mean():.4f}, max={w1.max():.4f}")
    print(f"Trọng số cạnh thích nghi tầng 2         : min={w2.min():.4f}, mean={w2.mean():.4f}, max={w2.max():.4f}")

    print("\n===== KẾT QUẢ IMPROVED GCN TRÊN TẬP TEST CORA =====")
    print(f"Test AUC-ROC   : {test_metrics['auc']:.4f}")
    print(f"Test AP        : {test_metrics['ap']:.4f}")
    print(f"Test Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"Test Precision : {test_metrics['precision']:.4f}")
    print(f"Test Recall    : {test_metrics['recall']:.4f}")
    print(f"Test F1-score  : {test_metrics['f1']:.4f}")
    print("\nConfusion Matrix:")
    print(test_metrics["cm"])

    # 7. Lưu kết quả vào results/tables/
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "dataset", "split", "params", "best_epoch", "stop_epoch",
            "val_auc", "val_ap", "test_auc", "test_ap",
            "test_accuracy", "test_precision", "test_recall", "test_f1",
        ])
        writer.writerow([
            "Improved GCN", "Cora", "test (seed=42)", total_params, best_epoch, stop_epoch,
            f"{best_val_auc:.4f}", f"{best_val_ap:.4f}",
            f"{test_metrics['auc']:.4f}", f"{test_metrics['ap']:.4f}",
            f"{test_metrics['accuracy']:.4f}", f"{test_metrics['precision']:.4f}",
            f"{test_metrics['recall']:.4f}", f"{test_metrics['f1']:.4f}",
        ])

    print(f"\nĐã lưu bảng kết quả tại: {output_csv}")


if __name__ == "__main__":
    main()

