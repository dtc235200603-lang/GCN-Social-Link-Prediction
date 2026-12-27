import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from common_neighbors import build_adjacency_sets, check_no_leakage


def compute_jaccard_scores(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
) -> np.ndarray:
    """
    Tính chỉ số Jaccard Coefficient cho từng cặp nút cần dự đoán:
        Jaccard(u, v) = |Gamma(u) ∩ Gamma(v)| / |Gamma(u) ∪ Gamma(v)|
    Nếu |Gamma(u) ∪ Gamma(v)| == 0 thì trả về 0.0 để tránh chia cho 0.
    """
    src_nodes = edge_label_index[0].tolist()
    dst_nodes = edge_label_index[1].tolist()

    scores = []
    for u, v in zip(src_nodes, dst_nodes):
        nu = neighbors[u]
        nv = neighbors[v]
        union_size = len(nu | nv)
        if union_size == 0:
            scores.append(0.0)
        else:
            scores.append(len(nu & nv) / union_size)

    return np.array(scores, dtype=np.float64)


def main():
    project_root = Path(__file__).resolve().parents[2]
    split_path = project_root / "data" / "splits" / "cora_split_seed42.pt"
    output_csv = project_root / "results" / "tables" / "jaccard_cora_results.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    # 1. Nạp đúng bộ chia cố định đã khóa cứng
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])
    test_edge_index = split_data["test"]["edge_index"]
    test_edge_label_index = split_data["test"]["edge_label_index"]
    test_edge_label = split_data["test"]["edge_label"]

    print("===== THÔNG TIN DỮ LIỆU ĐẦU VÀO =====")
    print(f"Số nút (num_nodes)    : {num_nodes}")
    print(f"test edge_index       : {tuple(test_edge_index.shape)}")
    print(f"test edge_label_index : {tuple(test_edge_label_index.shape)}")
    print(f"test edge_label       : {tuple(test_edge_label.shape)}")

    # 2. Xây dựng tập hàng xóm CHỈ từ test_edge_index (Train + Val)
    neighbors = build_adjacency_sets(test_edge_index, num_nodes)
    num_undirected_edges = sum(len(s) for s in neighbors) // 2
    print(f"Số cạnh vô hướng input: {num_undirected_edges}")

    # 3. Kiểm tra Data Leakage
    leaked_edges = check_no_leakage(neighbors, test_edge_label_index, test_edge_label)
    print(f"Kiểm tra Data Leakage (cạnh dương Test trong input graph): {leaked_edges}")
    if leaked_edges > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE: {leaked_edges} cạnh dương Test nằm trong input graph!")

    # 4. Tính điểm Jaccard và đánh giá AUC-ROC, AP
    scores = compute_jaccard_scores(neighbors, test_edge_label_index)
    y_true = test_edge_label.cpu().numpy().astype(int)

    auc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)

    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    pos_zero_ratio = (pos_scores == 0).mean() * 100
    neg_zero_ratio = (neg_scores == 0).mean() * 100

    print("\n===== KẾT QUẢ JACCARD COEFFICIENT (TẬP TEST CORA) =====")
    print(f"Test AUC-ROC : {auc:.4f}")
    print(f"Test AP      : {ap:.4f}")
    print("\n===== PHÂN TÍCH ĐIỂM JACCARD =====")
    print(
        f"Cặp dương (Pos) | Mean Jaccard: {pos_scores.mean():.4f} | Max Jaccard: {pos_scores.max():.4f} "
        f"| Tỷ lệ Jaccard == 0: {pos_zero_ratio:.2f}%"
    )
    print(
        f"Cặp âm    (Neg) | Mean Jaccard: {neg_scores.mean():.4f} | Max Jaccard: {neg_scores.max():.4f} "
        f"| Tỷ lệ Jaccard == 0: {neg_zero_ratio:.2f}%"
    )

    # 5. Lưu kết quả vào results/tables/
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "dataset", "split", "num_test_pairs", "auc_roc", "ap"])
        writer.writerow(["Jaccard", "Cora", "test (seed=42)", len(y_true), f"{auc:.4f}", f"{ap:.4f}"])

    print(f"\nĐã lưu bảng kết quả tại: {output_csv}")


if __name__ == "__main__":
    main()

