import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score


def build_adjacency_sets(edge_index: torch.Tensor, num_nodes: int) -> list[set[int]]:
    """
    Xây dựng danh sách tập hàng xóm vô hướng từ edge_index.
    - Đầu vào:
        edge_index: Tensor kích thước [2, E] chứa danh sách cạnh được phép quan sát.
        num_nodes: Tổng số nút trong đồ thị.
    - Đầu ra:
        neighbors: List gồm num_nodes phần tử, neighbors[u] là set các nút kề với u.
    """
    neighbors = [set() for _ in range(num_nodes)]
    src_nodes = edge_index[0].tolist()
    dst_nodes = edge_index[1].tolist()

    for u, v in zip(src_nodes, dst_nodes):
        if u != v:  # Bỏ qua self-loop nếu có
            neighbors[u].add(v)
            neighbors[v].add(u)

    return neighbors


def check_no_leakage(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
    edge_label: torch.Tensor,
) -> int:
    """
    Kiểm tra xem có cạnh dương nào của tập đánh giá bị lọt vào đồ thị đầu vào không.
    Trả về số cạnh bị rò rỉ (phải bằng 0).
    """
    pos_mask = edge_label == 1
    pos_src = edge_label_index[0][pos_mask].tolist()
    pos_dst = edge_label_index[1][pos_mask].tolist()

    leaked = sum(1 for u, v in zip(pos_src, pos_dst) if v in neighbors[u])
    return leaked


def compute_common_neighbors_scores(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
) -> np.ndarray:
    """
    Tính điểm Common Neighbors CN(u, v) = |Gamma(u) ∩ Gamma(v)| cho từng cặp nút cần dự đoán.
    """
    src_nodes = edge_label_index[0].tolist()
    dst_nodes = edge_label_index[1].tolist()

    scores = [len(neighbors[u] & neighbors[v]) for u, v in zip(src_nodes, dst_nodes)]
    return np.array(scores, dtype=np.float64)


def main():
    project_root = Path(__file__).resolve().parents[2]
    split_path = project_root / "data" / "splits" / "cora_split_seed42.pt"
    output_csv = project_root / "results" / "tables" / "common_neighbors_cora_results.csv"

    if not split_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {split_path}")

    # 1. Nạp đúng bộ chia cố định đã đồng bộ giữa Colab và Windows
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

    # 4. Tính điểm Common Neighbors và đánh giá AUC-ROC, AP
    scores = compute_common_neighbors_scores(neighbors, test_edge_label_index)
    y_true = test_edge_label.cpu().numpy().astype(int)

    auc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)

    # Thống kê bổ sung để giải thích vì sao CN mạnh/yếu trên Cora
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    pos_zero_ratio = (pos_scores == 0).mean() * 100
    neg_zero_ratio = (neg_scores == 0).mean() * 100

    print("\n===== KẾT QUẢ COMMON NEIGHBORS (TẬP TEST CORA) =====")
    print(f"Test AUC-ROC : {auc:.4f}")
    print(f"Test AP      : {ap:.4f}")
    print("\n===== PHÂN TÍCH ĐIỂM COMMON NEIGHBORS =====")
    print(
        f"Cặp dương (Pos) | Mean CN: {pos_scores.mean():.4f} | Max CN: {int(pos_scores.max())} "
        f"| Tỷ lệ CN == 0: {pos_zero_ratio:.2f}%"
    )
    print(
        f"Cặp âm    (Neg) | Mean CN: {neg_scores.mean():.4f} | Max CN: {int(neg_scores.max())} "
        f"| Tỷ lệ CN == 0: {neg_zero_ratio:.2f}%"
    )

    # 5. Lưu kết quả vào results/tables/
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "dataset", "split", "num_test_pairs", "auc_roc", "ap"])
        writer.writerow(["Common Neighbors", "Cora", "test (seed=42)", len(y_true), f"{auc:.4f}", f"{ap:.4f}"])

    print(f"\nĐã lưu bảng kết quả tại: {output_csv}")


if __name__ == "__main__":
    main()

