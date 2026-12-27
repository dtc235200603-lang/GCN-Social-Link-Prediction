import math
import torch


def build_adjacency_sets(edge_index: torch.Tensor, num_nodes: int) -> list[set[int]]:
    """
    Xây dựng danh sách tập hàng xóm vô hướng (không self-loop) từ edge_index.
    Chỉ sử dụng đồ thị đầu vào được phép cho từng tập (train/val/test).
    """
    neighbors = [set() for _ in range(num_nodes)]
    src_nodes = edge_index[0].tolist()
    dst_nodes = edge_index[1].tolist()

    for u, v in zip(src_nodes, dst_nodes):
        if u != v:
            neighbors[u].add(v)
            neighbors[v].add(u)

    return neighbors


def check_no_leakage(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
    edge_label: torch.Tensor,
) -> int:
    """Đếm số cạnh dương của tập đánh giá bị lọt vào đồ thị đầu vào (phải bằng 0)."""
    pos_mask = edge_label == 1
    pos_src = edge_label_index[0][pos_mask].tolist()
    pos_dst = edge_label_index[1][pos_mask].tolist()
    return sum(1 for u, v in zip(pos_src, pos_dst) if v in neighbors[u])


def compute_local_structural_features(
    edge_index: torch.Tensor,
    edge_label_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """
    Tính 2 đặc trưng cấu trúc cục bộ đã chuẩn hóa log1p cho từng cặp (u, v):
        [log(1 + CN(u, v)), log(1 + AA(u, v))]
    Lưu ý toán học: Trong đồ thị vô hướng không self-loop, tập hàng xóm chung
    Gamma(u) ∩ Gamma(v) và bậc của mọi hàng xóm chung w (w != u, w != v) hoàn toàn
    bất biến với sự tồn tại của chính cạnh (u, v), nên không gây rò rỉ nhãn (target leakage).
    """
    neighbors = build_adjacency_sets(edge_index, num_nodes)
    src_nodes = edge_label_index[0].tolist()
    dst_nodes = edge_label_index[1].tolist()

    feats = []
    for u, v in zip(src_nodes, dst_nodes):
        common = neighbors[u] & neighbors[v]
        cn = float(len(common))
        aa = 0.0
        for w in common:
            deg_w = len(neighbors[w])
            if deg_w > 1:
                aa += 1.0 / math.log(deg_w)
        feats.append((math.log1p(cn), math.log1p(aa)))

    return torch.tensor(feats, dtype=torch.float32)

