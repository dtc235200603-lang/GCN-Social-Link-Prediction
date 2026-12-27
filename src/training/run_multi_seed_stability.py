"""
Kiểm chứng độ ổn định thống kê qua 5 seed ngẫu nhiên (42, 43, 44, 45, 46)
giữa GCN Baseline và Improved GCN trên cùng bộ chia khóa cứng cora_split_seed42.pt.
Không ghi đè bất kỳ checkpoint nào trong models/.
"""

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

from src.models.gcn_baseline import GCNLinkPrediction
from src.models.improved_gcn import ImprovedGCNLinkPrediction
from src.utils.graph_features import (
    build_adjacency_sets,
    check_no_leakage,
    compute_local_structural_features,
)


def set_seed(seed: int) -> None:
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
    if local_struct_feats is not None:
        logits = model(x, edge_index, edge_label_index, local_struct_feats=local_struct_feats)
    else:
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
    }


def train_and_eval_one(
    model_name: str,
    seed: int,
    bundle: dict,
    device: torch.device,
    max_epochs: int = 200,
    patience: int = 20,
) -> dict:
    set_seed(seed)
    x = bundle["x"]
    in_dim = x.size(1)

    if model_name == "GCN Baseline":
        model = GCNLinkPrediction(in_channels=in_dim, hidden_channels=64, out_channels=64, dropout=0.3).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        use_struct = False
    elif model_name == "Improved GCN":
        model = ImprovedGCNLinkPrediction(
            in_channels=in_dim,
            hidden_channels=64,
            out_channels=64,
            dropout=0.3,
            struct_dim=2,
            struct_dropout=0.2,
            use_adaptive_weight=True,
            use_multilayer=True,
            use_mlp_decoder=True,
            use_local_struct=True,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
        use_struct = True
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    criterion = nn.BCEWithLogitsLoss()
    train_s = bundle["train_struct"] if use_struct else None
    val_s = bundle["val_struct"] if use_struct else None
    test_s = bundle["test_struct"] if use_struct else None

    best_val_auc = -1.0
    best_epoch = 0
    stop_epoch = max_epochs
    patience_cnt = 0
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        if use_struct:
            logits = model(x, bundle["train_ei"], bundle["train_eli"], local_struct_feats=train_s)
        else:
            logits = model(x, bundle["train_ei"], bundle["train_eli"])
        loss = criterion(logits, bundle["train_el"])
        loss.backward()
        optimizer.step()

        val_m = evaluate_split(model, x, bundle["val_ei"], bundle["val_eli"], bundle["val_el"], local_struct_feats=val_s)
        if val_m["auc"] > best_val_auc:
            best_val_auc = val_m["auc"]
            best_epoch = epoch
            patience_cnt = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                stop_epoch = epoch
                break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    test_m = evaluate_split(model, x, bundle["test_ei"], bundle["test_eli"], bundle["test_el"], local_struct_feats=test_s)

    print(
        f"[{model_name:<12s} | seed={seed}] BestEp={best_epoch:3d}/{stop_epoch:3d} | "
        f"Val AUC={best_val_auc:.4f} | Test AUC={test_m['auc']:.4f} | Test AP={test_m['ap']:.4f} | "
        f"Prec={test_m['precision']:.4f} | Rec={test_m['recall']:.4f} | F1={test_m['f1']:.4f} ({elapsed:.1f}s)"
    )

    return {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_auc": best_val_auc,
        "test_auc": test_m["auc"],
        "test_ap": test_m["ap"],
        "test_accuracy": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "train_seconds": elapsed,
    }


def main():
    seeds = [42, 43, 44, 45, 46]
    split_path = PROJECT_ROOT / "data" / "splits" / "cora_split_seed42.pt"
    detail_csv = PROJECT_ROOT / "results" / "tables" / "multi_seed_cora_detail.csv"
    summary_csv = PROJECT_ROOT / "results" / "tables" / "multi_seed_cora.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | Device: {device}")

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
        raise RuntimeError("PHÁT HIỆN DATA LEAKAGE!")

    bundle = {
        "x": split_data["x"].to(device),
        "train_ei": split_data["train"]["edge_index"].to(device),
        "train_eli": split_data["train"]["edge_label_index"].to(device),
        "train_el": split_data["train"]["edge_label"].float().to(device),
        "val_ei": split_data["val"]["edge_index"].to(device),
        "val_eli": split_data["val"]["edge_label_index"].to(device),
        "val_el": split_data["val"]["edge_label"],
        "test_ei": split_data["test"]["edge_index"].to(device),
        "test_eli": split_data["test"]["edge_label_index"].to(device),
        "test_el": split_data["test"]["edge_label"],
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

    print(f"\n===== ĐỢT 3: KIỂM CHỨNG ĐA SEED ({seeds}) TRÊN CORA =====")
    all_runs = []
    for model_name in ["GCN Baseline", "Improved GCN"]:
        for s in seeds:
            all_runs.append(train_and_eval_one(model_name, s, bundle, device))

    # Lưu chi tiết từng seed
    detail_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(detail_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "seed", "best_epoch", "val_auc",
            "test_auc", "test_ap", "test_accuracy", "test_precision", "test_recall", "test_f1",
            "train_seconds",
        ])
        for r in all_runs:
            writer.writerow([
                r["model"], r["seed"], r["best_epoch"], f"{r['val_auc']:.4f}",
                f"{r['test_auc']:.4f}", f"{r['test_ap']:.4f}", f"{r['test_accuracy']:.4f}",
                f"{r['test_precision']:.4f}", f"{r['test_recall']:.4f}", f"{r['test_f1']:.4f}",
                f"{r['train_seconds']:.2f}",
            ])

    # Tổng hợp Mean ± Std cho từng mô hình
    print("\n===== TỔNG KẾT ĐỘ ỔN ĐỊNH 5 SEEDS (MEAN ± STD) =====")
    summary_rows = []
    for model_name in ["GCN Baseline", "Improved GCN"]:
        runs = [r for r in all_runs if r["model"] == model_name]
        aucs = np.array([r["test_auc"] for r in runs])
        aps = np.array([r["test_ap"] for r in runs])
        accs = np.array([r["test_accuracy"] for r in runs])
        precs = np.array([r["test_precision"] for r in runs])
        recs = np.array([r["test_recall"] for r in runs])
        f1s = np.array([r["test_f1"] for r in runs])

        print(
            f"{model_name:<14s} | AUC: {aucs.mean():.4f} ± {aucs.std(ddof=1):.4f} "
            f"| AP: {aps.mean():.4f} ± {aps.std(ddof=1):.4f} "
            f"| Prec: {precs.mean():.4f} ± {precs.std(ddof=1):.4f} "
            f"| F1: {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f}"
        )
        summary_rows.append([
            model_name,
            len(seeds),
            ",".join(map(str, seeds)),
            f"{aucs.mean():.4f}", f"{aucs.std(ddof=1):.4f}", f"{aucs.mean():.4f} ± {aucs.std(ddof=1):.4f}",
            f"{aps.mean():.4f}", f"{aps.std(ddof=1):.4f}", f"{aps.mean():.4f} ± {aps.std(ddof=1):.4f}",
            f"{accs.mean():.4f} ± {accs.std(ddof=1):.4f}",
            f"{precs.mean():.4f} ± {precs.std(ddof=1):.4f}",
            f"{recs.mean():.4f} ± {recs.std(ddof=1):.4f}",
            f"{f1s.mean():.4f}", f"{f1s.std(ddof=1):.4f}", f"{f1s.mean():.4f} ± {f1s.std(ddof=1):.4f}",
        ])

    with open(summary_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "num_seeds", "seeds",
            "auc_mean", "auc_std", "auc_summary",
            "ap_mean", "ap_std", "ap_summary",
            "accuracy_summary", "precision_summary", "recall_summary",
            "f1_mean", "f1_std", "f1_summary",
        ])
        writer.writerows(summary_rows)

    print(f"\nĐã lưu bảng chi tiết : {detail_csv}")
    print(f"Đã lưu bảng tổng hợp : {summary_csv}")


if __name__ == "__main__":
    main()

