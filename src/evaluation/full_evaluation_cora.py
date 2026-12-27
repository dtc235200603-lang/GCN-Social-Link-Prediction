import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
from src.models.graphsage_baseline import GraphSAGELinkPrediction
from src.models.gat_baseline import GATLinkPrediction
from src.models.improved_gcn import ImprovedGCNLinkPrediction
from src.utils.graph_features import (
    build_adjacency_sets,
    check_no_leakage,
    compute_local_structural_features,
)


def compute_precision_recall_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> tuple[float, float]:
    """
    Tính Precision@K và Recall@K chuẩn, có xử lý chính xác trường hợp đồng hạng (ties)
    tại ngưỡng cắt K (đặc biệt quan trọng với các phương pháp heuristic có nhiều điểm bằng 0).
    Khi không có đồng hạng (các mô hình GNN), công thức trùng khớp 100% với cách đếm Top-K thông thường.
    """
    n_total = len(y_true)
    total_pos = int(y_true.sum())
    if k <= 0 or k > n_total or total_pos == 0:
        raise ValueError(f"Giá trị K={k} không hợp lệ cho tập gồm {n_total} mẫu ({total_pos} dương).")

    sorted_scores = np.sort(scores)[::-1]
    threshold = sorted_scores[k - 1]

    above_mask = scores > threshold
    equal_mask = scores == threshold

    n_above = int(above_mask.sum())
    pos_above = float(y_true[above_mask].sum())

    n_equal = int(equal_mask.sum())
    pos_equal = float(y_true[equal_mask].sum())

    remaining_slots = k - n_above
    expected_pos_in_ties = remaining_slots * (pos_equal / n_equal) if n_equal > 0 else 0.0

    tp_at_k = pos_above + expected_pos_in_ties
    precision_at_k = tp_at_k / k
    recall_at_k = tp_at_k / total_pos
    return precision_at_k, recall_at_k


def compute_heuristic_scores(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
) -> dict[str, tuple[np.ndarray, float]]:
    """Tính điểm dự đoán và thời gian suy luận cho cả 3 phương pháp heuristic (CN, Jaccard, AA)."""
    src_nodes = edge_label_index[0].tolist()
    dst_nodes = edge_label_index[1].tolist()

    results = {}

    t0 = time.perf_counter()
    cn_scores = np.array([len(neighbors[u] & neighbors[v]) for u, v in zip(src_nodes, dst_nodes)], dtype=np.float64)
    results["Common Neighbors"] = (cn_scores, (time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    jc_scores = []
    for u, v in zip(src_nodes, dst_nodes):
        nu, nv = neighbors[u], neighbors[v]
        union_len = len(nu | nv)
        jc_scores.append(len(nu & nv) / union_len if union_len > 0 else 0.0)
    results["Jaccard"] = (np.array(jc_scores, dtype=np.float64), (time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    aa_scores = []
    for u, v in zip(src_nodes, dst_nodes):
        aa = 0.0
        for w in neighbors[u] & neighbors[v]:
            deg_w = len(neighbors[w])
            if deg_w > 1:
                aa += 1.0 / math.log(deg_w)
        aa_scores.append(aa)
    results["Adamic-Adar"] = (np.array(aa_scores, dtype=np.float64), (time.perf_counter() - t0) * 1000.0)

    return results


@torch.no_grad()
def predict_gnn_probs(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_label_index: torch.Tensor,
    local_struct_feats: torch.Tensor | None = None,
) -> tuple[np.ndarray, float]:
    """Chạy suy luận 1 lần và đo thời gian suy luận (ms)."""
    model.eval()
    t0 = time.perf_counter()
    if local_struct_feats is not None:
        logits = model(x, edge_index, edge_label_index, local_struct_feats=local_struct_feats)
    else:
        logits = model(x, edge_index, edge_label_index)
    probs = torch.sigmoid(logits).cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs, elapsed_ms


def main():
    split_path = PROJECT_ROOT / "data" / "splits" / "cora_split_seed42.pt"
    models_dir = PROJECT_ROOT / "models"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    logs_dir = PROJECT_ROOT / "results" / "logs"

    full_csv = tables_dir / "full_comparison_cora.csv"
    degree_csv = tables_dir / "degree_group_analysis_cora.csv"
    preds_npz = logs_dir / "cora_test_predictions.npz"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version : {torch.__version__} | Device: {device}")

    # 1. Nạp dữ liệu Test cố định & kiểm tra chống Data Leakage
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])
    x = split_data["x"].to(device)
    test_edge_index = split_data["test"]["edge_index"].to(device)
    test_edge_label_index = split_data["test"]["edge_label_index"].to(device)
    test_edge_label = split_data["test"]["edge_label"]
    y_true = test_edge_label.cpu().numpy().astype(int)

    neighbors = build_adjacency_sets(split_data["test"]["edge_index"], num_nodes)
    leaked = check_no_leakage(neighbors, split_data["test"]["edge_label_index"], test_edge_label)
    print(f"Kiểm tra Data Leakage (Test): {leaked}")
    if leaked > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE: {leaked} cạnh!")

    # 2. Thu thập dự đoán cho 3 phương pháp Heuristic
    all_predictions = {}  # name -> (scores, is_prob, params, infer_ms)
    heuristic_res = compute_heuristic_scores(neighbors, split_data["test"]["edge_label_index"])
    for h_name in ["Jaccard", "Common Neighbors", "Adamic-Adar"]:
        scores, ms = heuristic_res[h_name]
        all_predictions[h_name] = (scores, False, 0, ms)

    # 3. Thu thập dự đoán cho 4 mô hình GNN từ các checkpoint đã lưu
    gnn_specs = [
        (
            "GraphSAGE",
            models_dir / "best_graphsage_baseline.pt",
            GraphSAGELinkPrediction(in_channels=x.size(1), hidden_channels=64, out_channels=64, dropout=0.3, normalize=True),
            False,
        ),
        (
            "GCN Baseline",
            models_dir / "best_gcn_baseline.pt",
            GCNLinkPrediction(in_channels=x.size(1), hidden_channels=64, out_channels=64, dropout=0.3),
            False,
        ),
        (
            "GAT",
            models_dir / "best_gat_baseline.pt",
            GATLinkPrediction(in_channels=x.size(1), hidden_channels=16, heads=4, out_channels=64, dropout=0.3),
            False,
        ),
        (
            "Improved GCN",
            models_dir / "best_improved_gcn.pt",
            ImprovedGCNLinkPrediction(
                in_channels=x.size(1),
                hidden_channels=64,
                out_channels=64,
                dropout=0.3,
                struct_dim=2,
                struct_dropout=0.2,
                use_adaptive_weight=True,
                use_multilayer=True,
                use_mlp_decoder=True,
                use_local_struct=True,
            ),
            True,
        ),
    ]

    t_struct0 = time.perf_counter()
    test_struct = compute_local_structural_features(
        split_data["test"]["edge_index"], split_data["test"]["edge_label_index"], num_nodes
    ).to(device)
    struct_ms = (time.perf_counter() - t_struct0) * 1000.0

    for name, ckpt_path, model, needs_struct in gnn_specs:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Thiếu checkpoint cho {name}: {ckpt_path}")
        model = model.to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        params = sum(p.numel() for p in model.parameters())
        probs, ms = predict_gnn_probs(
            model,
            x,
            test_edge_index,
            test_edge_label_index,
            local_struct_feats=test_struct if needs_struct else None,
        )
        total_ms = ms + (struct_ms if needs_struct else 0.0)
        all_predictions[name] = (probs, True, params, total_ms)

    # 4. Tính bảng tổng hợp đầy đủ 7 phương pháp (gồm Precision@K và Recall@K)
    k_values = [50, 100, 200, 500]
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== BẢNG TỔNG HỢP ĐẦY ĐỦ 7 PHƯƠNG PHÁP (TẬP TEST CORA) =====")
    header = (
        f"{'Phương pháp':<18s} | {'AUC':>6s} | {'AP':>6s} | {'F1':>6s} | "
        f"{'P@50':>6s} | {'P@100':>6s} | {'P@200':>6s} | {'P@500':>6s} | "
        f"{'R@100':>6s} | {'R@500':>6s} | {'ms':>6s}"
    )
    print(header)
    print("-" * len(header))

    full_rows = []
    for name, (scores, is_prob, params, infer_ms) in all_predictions.items():
        auc = roc_auc_score(y_true, scores)
        ap = average_precision_score(y_true, scores)

        if is_prob:
            y_pred = (scores >= 0.5).astype(int)
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
        else:
            acc = prec = rec = f1 = None

        pk = {}
        rk = {}
        for k in k_values:
            p_val, r_val = compute_precision_recall_at_k(y_true, scores, k)
            pk[k] = p_val
            rk[k] = r_val

        f1_str = f"{f1:.4f}" if f1 is not None else "   —  "
        print(
            f"{name:<18s} | {auc:.4f} | {ap:.4f} | {f1_str:>6s} | "
            f"{pk[50]:.4f} | {pk[100]:.4f} | {pk[200]:.4f} | {pk[500]:.4f} | "
            f"{rk[100]:.4f} | {rk[500]:.4f} | {infer_ms:6.1f}"
        )

        full_rows.append([
            name,
            "GNN" if is_prob else "Heuristic",
            params,
            f"{auc:.4f}",
            f"{ap:.4f}",
            f"{acc:.4f}" if acc is not None else "",
            f"{prec:.4f}" if prec is not None else "",
            f"{rec:.4f}" if rec is not None else "",
            f"{f1:.4f}" if f1 is not None else "",
            f"{pk[50]:.4f}", f"{pk[100]:.4f}", f"{pk[200]:.4f}", f"{pk[500]:.4f}",
            f"{rk[50]:.4f}", f"{rk[100]:.4f}", f"{rk[200]:.4f}", f"{rk[500]:.4f}",
            f"{infer_ms:.2f}",
        ])

    with open(full_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "group", "params", "auc_roc", "ap",
            "accuracy", "precision", "recall", "f1",
            "p_at_50", "p_at_100", "p_at_200", "p_at_500",
            "r_at_50", "r_at_100", "r_at_200", "r_at_500",
            "inference_ms",
        ])
        writer.writerows(full_rows)

    # 5. Phân tích hiệu năng theo nhóm bậc nút (dựa trên bậc trung bình 2 đầu mút trên đồ thị input Test)
    degrees = np.array([len(s) for s in neighbors], dtype=np.float64)
    src_np = split_data["test"]["edge_label_index"][0].cpu().numpy()
    dst_np = split_data["test"]["edge_label_index"][1].cpu().numpy()
    pair_avg_deg = 0.5 * (degrees[src_np] + degrees[dst_np])

    degree_groups = [
        ("Low degree (avg <= 2.5)", pair_avg_deg <= 2.5),
        ("Medium degree (2.5 < avg <= 5.0)", (pair_avg_deg > 2.5) & (pair_avg_deg <= 5.0)),
        ("High degree (avg > 5.0)", pair_avg_deg > 5.0),
    ]

    print("\n===== PHÂN TÍCH HIỆU NĂNG THEO NHÓM BẬC NÚT (PI 3.1) =====")
    degree_rows = []
    for g_label, mask in degree_groups:
        n_pairs = int(mask.sum())
        n_pos = int(y_true[mask].sum())
        n_neg = n_pairs - n_pos
        print(f"\n--- {g_label} | Tổng: {n_pairs} cặp (Pos: {n_pos}, Neg: {n_neg}) ---")
        for name, (scores, is_prob, _, _) in all_predictions.items():
            g_y = y_true[mask]
            g_s = scores[mask]
            g_auc = roc_auc_score(g_y, g_s)
            g_ap = average_precision_score(g_y, g_s)
            if is_prob:
                g_pred = (g_s >= 0.5).astype(int)
                g_f1 = f1_score(g_y, g_pred, zero_division=0)
                f1_txt = f"{g_f1:.4f}"
            else:
                g_f1 = None
                f1_txt = "  —   "
            print(f"  {name:<18s} | AUC: {g_auc:.4f} | AP: {g_ap:.4f} | F1: {f1_txt}")
            degree_rows.append([
                g_label, n_pairs, n_pos, n_neg, name,
                f"{g_auc:.4f}", f"{g_ap:.4f}",
                f"{g_f1:.4f}" if g_f1 is not None else "",
            ])

    with open(degree_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["degree_group", "num_pairs", "num_pos", "num_neg", "method", "auc_roc", "ap", "f1"])
        writer.writerows(degree_rows)

    # 6. Lưu dự đoán thô ra file .npz để Bước 8.2 vẽ biểu đồ ROC/PR/Confusion Matrix tức thì
    npz_payload = {"y_true": y_true, "pair_avg_deg": pair_avg_deg}
    for name, (scores, _, _, _) in all_predictions.items():
        safe_key = name.lower().replace(" ", "_").replace("-", "_")
        npz_payload[f"scores_{safe_key}"] = scores
    np.savez(preds_npz, **npz_payload)

    print(f"\nĐã lưu bảng tổng hợp 7 phương pháp : {full_csv}")
    print(f"Đã lưu phân tích theo bậc nút      : {degree_csv}")
    print(f"Đã lưu điểm dự đoán cho Bước 8.2   : {preds_npz}")


if __name__ == "__main__":
    main()

