import csv
import gzip
import random
import tarfile
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import to_undirected

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "facebook"
SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "facebook_split_seed42.pt"
STATS_CSV = PROJECT_ROOT / "results" / "tables" / "facebook_dataset_stats.csv"

URLS = {
    "facebook_combined.txt.gz": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
    "facebook.tar.gz": "https://snap.stanford.edu/data/facebook.tar.gz",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_if_needed() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in URLS.items():
        dst = RAW_DIR / filename
        if not dst.exists():
            print(f"Đang tải {filename} từ Stanford SNAP...")
            urllib.request.urlretrieve(url, dst)
            print(f"  Đã tải xong: {dst} ({dst.stat().st_size / 1024:.1f} KB)")
        else:
            print(f"Đã có sẵn: {dst} ({dst.stat().st_size / 1024:.1f} KB)")


def load_facebook_edges(gz_path: Path) -> tuple[list[tuple[int, int]], int]:
    """Đọc danh sách cạnh vô hướng duy nhất (không self-loop) từ facebook_combined.txt.gz."""
    edges_set = set()
    max_node = -1
    with gzip.open(gz_path, mode="rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u_str, v_str = line.split()
            u, v = int(u_str), int(v_str)
            max_node = max(max_node, u, v)
            if u != v:
                edges_set.add((min(u, v), max(u, v)))
    num_nodes = max_node + 1
    return sorted(edges_set), num_nodes


def load_unified_profile_features(tar_path: Path, num_nodes: int) -> tuple[torch.Tensor, int]:
    """
    Hợp nhất ma trận đặc trưng thuộc tính hồ sơ người dùng ẩn danh từ 10 ego-network
    trong facebook.tar.gz dựa theo tên thuộc tính chuẩn hóa trong các file .featnames.
    """
    extract_dir = RAW_DIR / "extracted"
    ego_dir = extract_dir / "facebook"
    if not ego_dir.exists():
        print("Đang giải nén facebook.tar.gz...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=extract_dir, filter="data")

    featname_files = sorted(ego_dir.glob("*.featnames"))
    if not featname_files:
        raise FileNotFoundError(f"Không tìm thấy file .featnames trong {ego_dir}")

    # 1. Tạo từ điển tên thuộc tính hợp nhất trên toàn bộ 10 ego-network
    global_feat_to_idx: dict[str, int] = {}
    ego_local_maps: dict[str, list[int]] = {}

    for fn_file in featname_files:
        ego_id = fn_file.stem
        local_to_global = []
        with open(fn_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) < 2:
                    continue
                canonical_name = parts[1].strip()
                if canonical_name not in global_feat_to_idx:
                    global_feat_to_idx[canonical_name] = len(global_feat_to_idx)
                local_to_global.append(global_feat_to_idx[canonical_name])
        ego_local_maps[ego_id] = local_to_global

    num_features = len(global_feat_to_idx)
    x_np = np.zeros((num_nodes, num_features), dtype=np.float32)

    # 2. Gán giá trị thuộc tính từ *.feat và *.egofeat cho từng nút
    for ego_id, local_to_global in ego_local_maps.items():
        feat_file = ego_dir / f"{ego_id}.feat"
        if feat_file.exists():
            with open(feat_file, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    node_id = int(parts[0])
                    if 0 <= node_id < num_nodes:
                        vals = parts[1:]
                        for local_idx, v in enumerate(vals):
                            if v == "1" and local_idx < len(local_to_global):
                                x_np[node_id, local_to_global[local_idx]] = 1.0

        egofeat_file = ego_dir / f"{ego_id}.egofeat"
        if egofeat_file.exists():
            ego_node = int(ego_id)
            with open(egofeat_file, encoding="utf-8") as f:
                vals = f.read().strip().split()
                if 0 <= ego_node < num_nodes:
                    for local_idx, v in enumerate(vals):
                        if v == "1" and local_idx < len(local_to_global):
                            x_np[ego_node, local_to_global[local_idx]] = 1.0

    # Chỉ giữ lại các cột đặc trưng xuất hiện ở ít nhất 1 người dùng
    non_empty_cols = x_np.sum(axis=0) > 0
    x_np = x_np[:, non_empty_cols]
    nodes_with_feats = int((x_np.sum(axis=1) > 0).sum())
    return torch.from_numpy(x_np), nodes_with_feats


def edge_set_from_index(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return {(min(u, v), max(u, v)) for u, v in zip(src, dst) if u != v}


def main():
    download_if_needed()

    # 1. Nạp đồ thị và đặc trưng thuộc tính nút
    undirected_edges, num_nodes = load_facebook_edges(RAW_DIR / "facebook_combined.txt.gz")
    x, nodes_with_feats = load_unified_profile_features(RAW_DIR / "facebook.tar.gz", num_nodes)

    # 2. Phân tích cấu trúc đồ thị bằng NetworkX
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(undirected_edges)

    degrees = [d for _, d in G.degree()]
    avg_deg = float(np.mean(degrees))
    min_deg = int(np.min(degrees))
    max_deg = int(np.max(degrees))
    density = float(nx.density(G))
    isolated = int(nx.number_of_isolates(G))
    components = list(nx.connected_components(G))
    num_components = len(components)
    largest_cc = max(len(c) for c in components)
    avg_clustering = float(nx.average_clustering(G))

    print("\n===== PHÂN TÍCH CẤU TRÚC ĐỒ THỊ SNAP FACEBOOK =====")
    print(f"Số nút (người dùng)       : {num_nodes}")
    print(f"Số cạnh vô hướng duy nhất : {len(undirected_edges)}")
    print(f"Kích thước ma trận X      : {tuple(x.shape)} (nút có đặc trưng > 0: {nodes_with_feats}/{num_nodes})")
    print(f"Average degree            : {avg_deg:.4f}")
    print(f"Min / Max degree          : {min_deg} / {max_deg}")
    print(f"Density                   : {density:.5f}")
    print(f"Isolated nodes            : {isolated}")
    print(f"Connected components      : {num_components} (Largest CC: {largest_cc} nút, {largest_cc/num_nodes*100:.2f}%)")
    print(f"Average clustering coeff. : {avg_clustering:.5f}")

    # Lưu bảng thống kê dữ liệu
    STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows([
            ("dataset", "SNAP ego-Facebook"),
            ("num_nodes", num_nodes),
            ("num_undirected_edges", len(undirected_edges)),
            ("num_features", x.size(1)),
            ("nodes_with_features", nodes_with_feats),
            ("avg_degree", f"{avg_deg:.4f}"),
            ("min_degree", min_deg),
            ("max_degree", max_deg),
            ("density", f"{density:.5f}"),
            ("isolated_nodes", isolated),
            ("connected_components", num_components),
            ("largest_cc", largest_cc),
            ("avg_clustering", f"{avg_clustering:.5f}"),
        ])

    # 3. Chia Train / Validation / Test đúng chuẩn giống hệt Cora (seed=42, 70/10/20, 1:1 neg)
    src = [u for u, _ in undirected_edges]
    dst = [v for _, v in undirected_edges]
    edge_index = to_undirected(torch.tensor([src, dst], dtype=torch.long), num_nodes=num_nodes)
    data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

    set_seed(42)
    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.2,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
    )
    train_data, val_data, test_data = transform(data)

    # 4. Kiểm tra chặt Data Leakage trước khi lưu
    train_pos = edge_set_from_index(train_data.edge_label_index[:, train_data.edge_label == 1])
    val_pos = edge_set_from_index(val_data.edge_label_index[:, val_data.edge_label == 1])
    test_pos = edge_set_from_index(test_data.edge_label_index[:, test_data.edge_label == 1])
    val_in = edge_set_from_index(val_data.edge_index)
    test_in = edge_set_from_index(test_data.edge_index)

    leak_checks = {
        "val_pos in val_input": len(val_pos & val_in),
        "test_pos in test_input": len(test_pos & test_in),
        "train_pos ∩ val_pos": len(train_pos & val_pos),
        "train_pos ∩ test_pos": len(train_pos & test_pos),
        "val_pos ∩ test_pos": len(val_pos & test_pos),
    }

    print("\n===== KIỂM TRA DATA LEAKAGE (SNAP FACEBOOK) =====")
    for k, v in leak_checks.items():
        print(f"  {k:<25s}: {v}")
    if any(v > 0 for v in leak_checks.values()):
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE: {leak_checks}")

    # 5. Lưu bộ chia cố định dưới dạng tensor thuần (an toàn weights_only=True)
    split_payload = {
        "x": train_data.x.detach().cpu().clone(),
        "num_nodes": int(num_nodes),
        "train": {
            "edge_index": train_data.edge_index.detach().cpu().clone(),
            "edge_label_index": train_data.edge_label_index.detach().cpu().clone(),
            "edge_label": train_data.edge_label.detach().cpu().clone(),
        },
        "val": {
            "edge_index": val_data.edge_index.detach().cpu().clone(),
            "edge_label_index": val_data.edge_label_index.detach().cpu().clone(),
            "edge_label": val_data.edge_label.detach().cpu().clone(),
        },
        "test": {
            "edge_index": test_data.edge_index.detach().cpu().clone(),
            "edge_label_index": test_data.edge_label_index.detach().cpu().clone(),
            "edge_label": test_data.edge_label.detach().cpu().clone(),
        },
        "metadata": {
            "dataset": "SNAP ego-Facebook",
            "seed": 42,
            "num_val": 0.1,
            "num_test": 0.2,
            "is_undirected": True,
            "add_negative_train_samples": True,
            "neg_sampling_ratio": 1.0,
            "torch_version": str(torch.__version__),
        },
    }

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(split_payload, SPLIT_PATH)
    loaded = torch.load(SPLIT_PATH, map_location="cpu", weights_only=True)

    print("\n===== KẾT QUẢ CHIA & KHÓA CỨNG SNAP FACEBOOK =====")
    print(f"File split: {SPLIT_PATH} ({SPLIT_PATH.stat().st_size / (1024*1024):.2f} MB)")
    for name in ["train", "val", "test"]:
        s = loaded[name]
        pos_cnt = int((s["edge_label"] == 1).sum().item())
        neg_cnt = int((s["edge_label"] == 0).sum().item())
        print(
            f"  {name.upper():5s} | edge_index: {tuple(s['edge_index'].shape)} "
            f"| edge_label_index: {tuple(s['edge_label_index'].shape)} "
            f"| Pos: {pos_cnt} | Neg: {neg_cnt}"
        )
    print(f"Đã lưu bảng thống kê tại: {STATS_CSV}")


if __name__ == "__main__":
    main()

