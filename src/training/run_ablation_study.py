import copy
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
    """Cố định đồng thời seed cho Python, NumPy và PyTorch trước mỗi biến thể."""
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
    }


def run_single_variant(
    name: str,
    cfg: dict,
    data_bundle: dict,
    device: torch.device,
    seed: int = 42,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    max_epochs: int = 200,
    patience: int = 20,
) -> dict:
    """Huấn luyện và đánh giá 1 biến thể của Improved GCN với cùng quy trình Early Stopping."""
    set_seed(seed)
    x = data_bundle["x"]

    model = ImprovedGCNLinkPrediction(
        in_channels=x.size(1),
        hidden_channels=64,
        out_channels=64,
        dropout=0.3,
        struct_dim=2,
        struct_dropout=0.2,
        use_adaptive_weight=cfg["use_adaptive_weight"],
        use_multilayer=cfg["use_multilayer"],
        use_mlp_decoder=cfg["use_mlp_decoder"],
        use_local_struct=cfg["use_local_struct"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    train_s = data_bundle["train_struct"] if cfg["use_local_struct"] else None
    val_s = data_bundle["val_struct"] if cfg["use_local_struct"] else None
    test_s = data_bundle["test_struct"] if cfg["use_local_struct"] else None

    best_val_auc = -1.0
    best_val_ap = -1.0
    best_epoch = 0
    stop_epoch = max_epochs
    patience_counter = 0
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(
            x,
            data_bundle["train_edge_index"],
            data_bundle["train_edge_label_index"],
            local_struct_feats=train_s,
        )
        loss = criterion(logits, data_bundle["train_edge_label"])
        loss.backward()
        optimizer.step()

        val_m = evaluate_split(
            model,
            x,
            data_bundle["val_edge_index"],
            data_bundle["val_edge_label_index"],
            data_bundle["val_edge_label"],
            local_struct_feats=val_s,
        )

        if val_m["auc"] > best_val_auc:
            best_val_auc = val_m["auc"]
            best_val_ap = val_m["ap"]
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            stop_epoch = epoch
            break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)

    test_m = evaluate_split(
        model,
        x,
        data_bundle["test_edge_index"],
        data_bundle["test_edge_label_index"],
        data_bundle["test_edge_label"],
        local_struct_feats=test_s,
    )

    print(
        f"[{name:<32s}] Params: {total_params:6d} | BestEp: {best_epoch:3d}/{stop_epoch:3d} | "
        f"Val AUC: {best_val_auc:.4f} | Test AUC: {test_m['auc']:.4f} | Test AP: {test_m['ap']:.4f} | "
        f"Prec: {test_m['precision']:.4f} | Rec: {test_m['recall']:.4f} | F1: {test_m['f1']:.4f} "
        f"({elapsed:.1f}s)"
    )

    return {
        "variant": name,
        **cfg,
        "params": total_params,
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "val_auc": best_val_auc,
        "val_ap": best_val_ap,
        "test_auc": test_m["auc"],
        "test_ap": test_m["ap"],
        "test_accuracy": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "train_seconds": elapsed,
    }


def main():
    split_path = PROJECT_ROOT / "data" / "splits" / "cora_split_seed42.pt"
    output_csv = PROJECT_ROOT / "results" / "tables" / "ablation_study_cora.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version : {torch.__version__} | Device: {device}")

    # 1. Nạp đúng bộ chia cố định và kiểm tra chống Data Leakage
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])

    val_leak = check_no_leakage(
        build_adjacency_sets(split_data["val"]["edge_index"], num_nodes),
        split_data["val"]["edge_label_index"],
        split_data["val"]["edge_label"],
    )
    test_leak = check_no_leakage(
        build_adjacency_sets(split_data["test"]["edge_index"], num_nodes),
        split_data["test"]["edge_label_index"],
        split_data["test"]["edge_label"],
    )
    print(f"Kiểm tra Data Leakage | Val: {val_leak} | Test: {test_leak}")
    if val_leak > 0 or test_leak > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE! val={val_leak}, test={test_leak}")

    # 2. Tính sẵn đặc trưng cấu trúc cục bộ [log1p(CN), log1p(AA)] một lần duy nhất
    data_bundle = {
        "x": split_data["x"].to(device),
        "train_edge_index": split_data["train"]["edge_index"].to(device),
        "train_edge_label_index": split_data["train"]["edge_label_index"].to(device),
        "train_edge_label": split_data["train"]["edge_label"].float().to(device),
        "val_edge_index": split_data["val"]["edge_index"].to(device),
        "val_edge_label_index": split_data["val"]["edge_label_index"].to(device),
        "val_edge_label": split_data["val"]["edge_label"],
        "test_edge_index": split_data["test"]["edge_index"].to(device),
        "test_edge_label_index": split_data["test"]["edge_label_index"].to(device),
        "test_edge_label": split_data["test"]["edge_label"],
        "train_struct": compute_local_structural_features(
            split_data["train"]["edge_index"], split_data["train"]["edge_label_index"], num_nodes
        ).to(device),
        "val_struct": compute_local_structural_features(
            split_data["val"]["edge_index"], split_data["val"]["edge_label_index"], num_nodes
        ).to(device),
        "test_struct": compute_local_structural_features(
            split_data["test"]["edge_index"], split_data["test"]["edge_label_index"], num_nodes
        ).to(device),
    }

    # 3. Danh sách 5 cấu hình Ablation Study (Full + loại bỏ từng thành phần)
    variants = [
        (
            "Improved GCN (Full)",
            {
                "use_adaptive_weight": True,
                "use_multilayer": True,
                "use_mlp_decoder": True,
                "use_local_struct": True,
            },
        ),
        (
            "w/o Local Struct (CN/AA)",
            {
                "use_adaptive_weight": True,
                "use_multilayer": True,
                "use_mlp_decoder": True,
                "use_local_struct": False,
            },
        ),
        (
            "w/o Adaptive Edge Weight",
            {
                "use_adaptive_weight": False,
                "use_multilayer": True,
                "use_mlp_decoder": True,
                "use_local_struct": True,
            },
        ),
        (
            "w/o Multi-Layer Aggregation",
            {
                "use_adaptive_weight": True,
                "use_multilayer": False,
                "use_mlp_decoder": True,
                "use_local_struct": True,
            },
        ),
        (
            "w/o Hadamard-MLP (Dot Product)",
            {
                "use_adaptive_weight": True,
                "use_multilayer": True,
                "use_mlp_decoder": False,
                "use_local_struct": True,
            },
        ),
    ]

    print("\n===== BẮT ĐẦU ABLATION STUDY TRÊN CORA (SEED=42) =====")
    results = []
    for name, cfg in variants:
        res = run_single_variant(name, cfg, data_bundle, device=device)
        results.append(res)

    full_auc = results[0]["test_auc"]
    full_ap = results[0]["test_ap"]
    full_f1 = results[0]["test_f1"]

    # 4. Lưu bảng kết quả Ablation Study
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant", "use_adaptive_weight", "use_multilayer", "use_mlp_decoder", "use_local_struct",
            "params", "best_epoch", "stop_epoch", "val_auc", "val_ap",
            "test_auc", "test_ap", "test_accuracy", "test_precision", "test_recall", "test_f1",
            "delta_auc_vs_full", "delta_ap_vs_full", "delta_f1_vs_full",
        ])
        for r in results:
            writer.writerow([
                r["variant"], r["use_adaptive_weight"], r["use_multilayer"],
                r["use_mlp_decoder"], r["use_local_struct"],
                r["params"], r["best_epoch"], r["stop_epoch"],
                f"{r['val_auc']:.4f}", f"{r['val_ap']:.4f}",
                f"{r['test_auc']:.4f}", f"{r['test_ap']:.4f}",
                f"{r['test_accuracy']:.4f}", f"{r['test_precision']:.4f}",
                f"{r['test_recall']:.4f}", f"{r['test_f1']:.4f}",
                f"{r['test_auc'] - full_auc:+.4f}",
                f"{r['test_ap'] - full_ap:+.4f}",
                f"{r['test_f1'] - full_f1:+.4f}",
            ])

    print(f"\nĐã lưu bảng Ablation Study tại: {output_csv}")


if __name__ == "__main__":
    main()

