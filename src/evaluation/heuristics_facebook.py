import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.graph_features import build_adjacency_sets, check_no_leakage


def compute_precision_recall_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> tuple[float, float]:
    """Tính Precision@K và Recall@K chuẩn có xử lý đồng hạng (ties)."""
    total_pos = int(y_true.sum())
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
    return tp_at_k / k, tp_at_k / total_pos


def main():
    split_path = PROJECT_ROOT / "data" / "splits" / "facebook_split_seed42.pt"
    output_csv = PROJECT_ROOT / "results" / "tables" / "heuristics_facebook_results.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    # 1. Nạp dữ liệu Test cố định của SNAP Facebook
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])
    test_edge_index = split_data["test"]["edge_index"]
    test_edge_label_index = split_data["test"]["edge_label_index"]
    test_edge_label = split_data["test"]["edge_label"]
    y_true = test_edge_label.cpu().numpy().astype(int)

    print("===== THÔNG TIN DỮ LIỆU SNAP FACEBOOK (TEST) =====")
    print(f"Số nút                : {num_nodes}")
    print(f"test edge_index       : {tuple(test_edge_index.shape)}")
    print(f"test edge_label_index : {tuple(test_edge_label_index.shape)} (Pos: {int(y_true.sum())}, Neg: {int((y_true == 0).sum())})")

    # 2. Xây dựng tập hàng xóm CHỈ từ test_edge_index và kiểm tra Data Leakage
    neighbors = build_adjacency_sets(test_edge_index, num_nodes)
    num_undirected_edges = sum(len(s) for s in neighbors) // 2
    leaked = check_no_leakage(neighbors, test_edge_label_index, test_edge_label)
    print(f"Số cạnh vô hướng input: {num_undirected_edges}")
    print(f"Kiểm tra Data Leakage : {leaked}")
    if leaked > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE: {leaked} cạnh!")

    src_nodes = test_edge_label_index[0].tolist()
    dst_nodes = test_edge_label_index[1].tolist()

    # 3. Tính 3 phương pháp Heuristic
    t0 = time.perf_counter()
    cn_scores = np.array([len(neighbors[u] & neighbors[v]) for u, v in zip(src_nodes, dst_nodes)], dtype=np.float64)
    cn_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    jc_scores = []
    for u, v in zip(src_nodes, dst_nodes):
        nu, nv = neighbors[u], neighbors[v]
        u_len = len(nu | nv)
        jc_scores.append(len(nu & nv) / u_len if u_len > 0 else 0.0)
    jc_scores = np.array(jc_scores, dtype=np.float64)
    jc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    aa_scores = []
    for u, v in zip(src_nodes, dst_nodes):
        aa = 0.0
        for w in neighbors[u] & neighbors[v]:
            deg_w = len(neighbors[w])
            if deg_w > 1:
                aa += 1.0 / math.log(deg_w)
        aa_scores.append(aa)
    aa_scores = np.array(aa_scores, dtype=np.float64)
    aa_ms = (time.perf_counter() - t0) * 1000.0

    methods = [
        ("Jaccard", jc_scores, jc_ms),
        ("Common Neighbors", cn_scores, cn_ms),
        ("Adamic-Adar", aa_scores, aa_ms),
    ]

    # 4. Đánh giá và lưu kết quả
    print("\n===== KẾT QUẢ 3 PHƯƠNG PHÁP HEURISTIC TRÊN SNAP FACEBOOK =====")
    print(
        f"{'Phương pháp':<18s} | {'AUC':>6s} | {'AP':>6s} | {'P@100':>6s} | {'P@500':>6s} | "
        f"{'R@500':>6s} | {'Pos==0':>7s} | {'Neg==0':>7s} | {'ms':>7s}"
    )
    print("-" * 92)

    rows = []
    for name, scores, ms in methods:
        auc = roc_auc_score(y_true, scores)
        ap = average_precision_score(y_true, scores)
        p100, r100 = compute_precision_recall_at_k(y_true, scores, 100)
        p500, r500 = compute_precision_recall_at_k(y_true, scores, 500)
        pos_zero = (scores[y_true == 1] == 0).mean() * 100.0
        neg_zero = (scores[y_true == 0] == 0).mean() * 100.0

        print(
            f"{name:<18s} | {auc:.4f} | {ap:.4f} | {p100:.4f} | {p500:.4f} | "
            f"{r500:.4f} | {pos_zero:6.2f}% | {neg_zero:6.2f}% | {ms:7.1f}"
        )

        rows.append([
            name, "SNAP Facebook", "test (seed=42)", len(y_true),
            f"{auc:.4f}", f"{ap:.4f}",
            f"{p100:.4f}", f"{p500:.4f}", f"{r100:.4f}", f"{r500:.4f}",
            f"{pos_zero:.2f}%", f"{neg_zero:.2f}%", f"{ms:.2f}",
        ])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "dataset", "split", "num_test_pairs",
            "auc_roc", "ap", "p_at_100", "p_at_500", "r_at_100", "r_at_500",
            "pos_zero_ratio", "neg_zero_ratio", "inference_ms",
        ])
        writer.writerows(rows)

    print(f"\nĐã lưu bảng kết quả tại: {output_csv}")


if __name__ == "__main__":
    main()

