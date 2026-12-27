import gc
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from web import config

PROJECT_ROOT = config.PROJECT_ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.graph_features import build_adjacency_sets, check_no_leakage

CORA_CLASS_NAMES = [
    "Theory",
    "Reinforcement Learning",
    "Genetic Algorithms",
    "Neural Networks",
    "Probabilistic Methods",
    "Case Based",
    "Rule Learning",
]

DATASET_REGISTRY = {
    "cora": {
        "key": "cora",
        "name": "Cora",
        "subtitle": "Mạng trích dẫn bài báo khoa học (đồ thị thưa)",
        "node_label": "Bài báo",
        "split_file": config.SPLITS_DIR / "cora_split_seed42.pt",
        "web_bundle_file": config.PROCESSED_DIR / "web_bundle_cora.pt",
        "baseline_ckpt": config.MODELS_DIR / "best_gcn_baseline.pt",
        "improved_ckpt": config.MODELS_DIR / "best_improved_gcn.pt",
        "full_stats": {
            "total_nodes": 2708,
            "total_undirected_edges": 5278,
            "num_features": 1433,
            "avg_degree": 3.8981,
            "density": 0.00144,
            "connected_components": 78,
            "avg_clustering": 0.24067,
        },
    },
    "facebook": {
        "key": "facebook",
        "name": "SNAP ego-Facebook",
        "subtitle": "Mạng xã hội bạn bè người dùng thực tế (đồ thị dày)",
        "node_label": "Người dùng",
        "split_file": config.SPLITS_DIR / "facebook_split_seed42.pt",
        "web_bundle_file": config.PROCESSED_DIR / "web_bundle_facebook.pt",
        "baseline_ckpt": config.MODELS_DIR / "best_gcn_baseline_facebook.pt",
        "improved_ckpt": config.MODELS_DIR / "best_improved_gcn_facebook.pt",
        "full_stats": {
            "total_nodes": 4039,
            "total_undirected_edges": 88234,
            "num_features": 1406,
            "avg_degree": 43.6910,
            "density": 0.01082,
            "connected_components": 1,
            "avg_clustering": 0.60555,
        },
    },
}


class LightweightMLPDecoder(nn.Module):
    """Bộ giải mã Hadamard-MLP thuần PyTorch (không phụ thuộc PyG, dùng cho chế độ LOW_MEMORY_MODE trên Render)."""

    def __init__(self, out_channels: int = 64, hidden_channels: int = 64, struct_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.decoder_mlp = nn.Sequential(
            nn.Linear(out_channels * 2 + struct_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def decode(
        self,
        z: torch.Tensor,
        edge_label_index: torch.Tensor,
        local_struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_label_index[0], edge_label_index[1]
        pair_feat = torch.cat([z[src] * z[dst], torch.abs(z[src] - z[dst]), local_struct_feats], dim=-1)
        return self.decoder_mlp(pair_feat).squeeze(-1)


@dataclass
class DatasetBundle:
    key: str
    info: dict
    num_nodes: int
    num_features: int
    has_features: np.ndarray
    x_np: np.ndarray | None
    x_norms: np.ndarray | None
    x_csr_indptr: np.ndarray | None
    x_csr_indices: np.ndarray | None
    x_csr_values: np.ndarray | None
    y_labels: list[int] | None
    neighbors: list[set[int]]
    degrees: np.ndarray
    num_observed_edges: int
    test_pos_set: set[tuple[int, int]]
    test_pos_by_node: dict[int, set[int]]
    baseline_model: nn.Module | None
    improved_model: nn.Module
    z_baseline: torch.Tensor
    z_improved: torch.Tensor
    baseline_params: int
    improved_params: int
    load_seconds: float
    demo_presets: list[dict]
    loaded_mode: str
    improved_layer_weights: list[float]

    def decode_baseline(self, pair_index: torch.Tensor) -> torch.Tensor:
        if self.baseline_model is not None:
            return self.baseline_model.decode(self.z_baseline, pair_index)
        src, dst = pair_index[0], pair_index[1]
        return (self.z_baseline[src] * self.z_baseline[dst]).sum(dim=1)

    def decode_improved(self, pair_index: torch.Tensor, local_struct_feats: torch.Tensor) -> torch.Tensor:
        return self.improved_model.decode(
            self.z_improved, pair_index, local_struct_feats=local_struct_feats
        )

    def safe_cosine(self, u: int, v: int) -> float | None:
        """Tính Cosine Similarity chính xác giữa vector thuộc tính của u và v (hỗ trợ cả dạng đặc và CSR tiết kiệm RAM)."""
        if not (bool(self.has_features[u]) and bool(self.has_features[v])):
            return None

        if self.x_np is not None and self.x_norms is not None:
            sim = float(np.dot(self.x_np[u], self.x_np[v]) / (float(self.x_norms[u]) * float(self.x_norms[v])))
            return round(max(0.0, min(1.0, sim)), 4)

        # Dạng CSR đã chuẩn hóa đơn vị (LOW_MEMORY_MODE): hai con trỏ tính tích vô hướng chính xác 100%
        u_start, u_end = int(self.x_csr_indptr[u]), int(self.x_csr_indptr[u + 1])
        v_start, v_end = int(self.x_csr_indptr[v]), int(self.x_csr_indptr[v + 1])
        u_cols, u_vals = self.x_csr_indices[u_start:u_end], self.x_csr_values[u_start:u_end]
        v_cols, v_vals = self.x_csr_indices[v_start:v_end], self.x_csr_values[v_start:v_end]

        i = j = 0
        dot = 0.0
        nu, nv = len(u_cols), len(v_cols)
        while i < nu and j < nv:
            cu, cv = int(u_cols[i]), int(v_cols[j])
            if cu == cv:
                dot += float(u_vals[i]) * float(v_vals[j])
                i += 1
                j += 1
            elif cu < cv:
                i += 1
            else:
                j += 1
        return round(max(0.0, min(1.0, dot)), 4)


class ModelManager:
    """
    Quản lý nạp lazy-load + giới hạn LRU cache (MAX_CACHED_DATASETS) cho Cora & SNAP Facebook.
    Hỗ trợ 2 chế độ:
      - LOW_MEMORY_MODE=0 (Localhost): nạp đầy đủ checkpoint & split gốc.
      - LOW_MEMORY_MODE=1 (Render 512MB RAM): nạp gói nhẹ web_bundle_*.pt không cần PyG lúc suy luận.
    """

    def __init__(
        self,
        low_memory_mode: bool | None = None,
        max_cached_datasets: int | None = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.low_memory_mode = config.LOW_MEMORY_MODE if low_memory_mode is None else low_memory_mode
        self.max_cached_datasets = config.MAX_CACHED_DATASETS if max_cached_datasets is None else max(1, max_cached_datasets)
        self._cache: OrderedDict[str, DatasetBundle] = OrderedDict()
        self._lock = threading.Lock()

    def list_datasets(self) -> list[dict]:
        items = []
        for key, cfg in DATASET_REGISTRY.items():
            full_ready = (
                cfg["split_file"].exists()
                and cfg["baseline_ckpt"].exists()
                and cfg["improved_ckpt"].exists()
            )
            lite_ready = cfg["web_bundle_file"].exists()
            available = lite_ready if self.low_memory_mode else (full_ready or lite_ready)
            loaded = key in self._cache
            presets = self._cache[key].demo_presets if loaded else []
            items.append({
                "key": key,
                "name": cfg["name"],
                "subtitle": cfg["subtitle"],
                "node_label": cfg["node_label"],
                "available": available,
                "loaded": loaded,
                "stats": cfg["full_stats"],
                "demo_presets": presets,
            })
        return items

    def get_bundle(self, dataset_key: str) -> DatasetBundle:
        key = dataset_key.strip().lower()
        if key not in DATASET_REGISTRY:
            raise ValueError(
                f"Dataset '{dataset_key}' không tồn tại. Chỉ hỗ trợ: {list(DATASET_REGISTRY.keys())}."
            )

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            # Giải phóng dataset cũ nhất nếu chạm giới hạn RAM (LRU)
            while len(self._cache) >= self.max_cached_datasets:
                self._cache.popitem(last=False)
                gc.collect()

            cfg = DATASET_REGISTRY[key]
            use_lite = self.low_memory_mode and cfg["web_bundle_file"].exists()
            if not use_lite and not cfg["split_file"].exists() and cfg["web_bundle_file"].exists():
                use_lite = True

            bundle = self._load_lite_bundle(key) if use_lite else self._load_full_bundle(key)
            self._cache[key] = bundle
            return bundle

    def _load_lite_bundle(self, key: str) -> DatasetBundle:
        """Nạp gói siêu nhẹ web_bundle_*.pt (tối ưu cho Render 512MB RAM, không cần import PyG)."""
        t0 = time.perf_counter()
        cfg = DATASET_REGISTRY[key]
        bundle_path: Path = cfg["web_bundle_file"]
        if not bundle_path.exists():
            raise FileNotFoundError(f"Không tìm thấy gói web nhẹ: {bundle_path}")

        data = torch.load(bundle_path, map_location="cpu", weights_only=True)
        num_nodes = int(data["num_nodes"])
        num_features = int(data["num_features"])
        obs_edge_index = data["obs_edge_index"]
        test_pos_ei = data["test_pos_edge_index"]

        neighbors = build_adjacency_sets(obs_edge_index, num_nodes)
        degrees = np.array([len(s) for s in neighbors], dtype=np.int32)
        num_observed_edges = int(degrees.sum() // 2)

        test_pos_set: set[tuple[int, int]] = set()
        test_pos_by_node: dict[int, set[int]] = {}
        for u, v in zip(test_pos_ei[0].tolist(), test_pos_ei[1].tolist()):
            if u != v:
                test_pos_set.add((min(u, v), max(u, v)))
                test_pos_by_node.setdefault(u, set()).add(v)
                test_pos_by_node.setdefault(v, set()).add(u)

        z_baseline = data["z_baseline"].to(self.device)
        z_improved = data["z_improved"].to(self.device)
        if not torch.isfinite(z_baseline).all() or not torch.isfinite(z_improved).all():
            raise RuntimeError(f"Embedding NaN/Inf trong gói nhẹ {key}.")

        decoder = LightweightMLPDecoder(out_channels=64, hidden_channels=64, struct_dim=2, dropout=0.3).to(self.device)
        decoder.decoder_mlp.load_state_dict(data["improved_decoder_state"])
        decoder.eval()

        y_labels = data["y"].tolist() if "y" in data and data["y"] is not None else None
        presets = self._build_demo_presets(key, degrees, test_pos_by_node)
        raw_lw = data.get("improved_layer_weights")
        layer_weights = (
            [round(float(x), 4) for x in raw_lw.tolist()]
            if raw_lw is not None
            else [0.3333, 0.3333, 0.3334]
        )

        return DatasetBundle(
            key=key,
            info=cfg,
            num_nodes=num_nodes,
            num_features=num_features,
            has_features=data["has_features"].numpy().astype(bool),
            x_np=None,
            x_norms=None,
            x_csr_indptr=data["x_csr_indptr"].numpy(),
            x_csr_indices=data["x_csr_indices"].numpy(),
            x_csr_values=data["x_csr_values"].numpy(),
            y_labels=y_labels,
            neighbors=neighbors,
            degrees=degrees,
            num_observed_edges=num_observed_edges,
            test_pos_set=test_pos_set,
            test_pos_by_node=test_pos_by_node,
            baseline_model=None,
            improved_model=decoder,
            z_baseline=z_baseline,
            z_improved=z_improved,
            baseline_params=int(data["baseline_params"]),
            improved_params=int(data["improved_params"]),
            load_seconds=round(time.perf_counter() - t0, 3),
            demo_presets=presets,
            loaded_mode="low_memory_bundle",
            improved_layer_weights=layer_weights,
        )

    def _load_full_bundle(self, key: str) -> DatasetBundle:
        """Nạp đầy đủ kiến trúc PyG + checkpoint gốc trên Localhost."""
        from src.models.gcn_baseline import GCNLinkPrediction
        from src.models.improved_gcn import ImprovedGCNLinkPrediction

        t0 = time.perf_counter()
        cfg = DATASET_REGISTRY[key]

        for label, path in [
            ("file split", cfg["split_file"]),
            ("checkpoint GCN Baseline", cfg["baseline_ckpt"]),
            ("checkpoint Improved GCN", cfg["improved_ckpt"]),
        ]:
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy {label} cho {key}: {path}")

        split_data = torch.load(cfg["split_file"], map_location="cpu", weights_only=True)
        num_nodes = int(split_data["num_nodes"])
        x_cpu = split_data["x"].float()
        num_features = int(x_cpu.size(1))
        y_labels = split_data["y"].tolist() if "y" in split_data and split_data["y"] is not None else None

        obs_edge_index = split_data["test"]["edge_index"]
        test_edge_label_index = split_data["test"]["edge_label_index"]
        test_edge_label = split_data["test"]["edge_label"]

        neighbors = build_adjacency_sets(obs_edge_index, num_nodes)
        leaked = check_no_leakage(neighbors, test_edge_label_index, test_edge_label)
        if leaked > 0:
            raise RuntimeError(f"Phát hiện Data Leakage ({leaked} cạnh) trong {cfg['split_file']}")

        degrees = np.array([len(s) for s in neighbors], dtype=np.int32)
        num_observed_edges = int(degrees.sum() // 2)

        pos_mask = test_edge_label == 1
        pos_src = test_edge_label_index[0][pos_mask].tolist()
        pos_dst = test_edge_label_index[1][pos_mask].tolist()
        test_pos_set: set[tuple[int, int]] = set()
        test_pos_by_node: dict[int, set[int]] = {}
        for u, v in zip(pos_src, pos_dst):
            if u != v:
                test_pos_set.add((min(u, v), max(u, v)))
                test_pos_by_node.setdefault(u, set()).add(v)
                test_pos_by_node.setdefault(v, set()).add(u)

        baseline_model = GCNLinkPrediction(
            in_channels=num_features, hidden_channels=64, out_channels=64, dropout=0.3
        ).to(self.device)
        baseline_model.load_state_dict(
            torch.load(cfg["baseline_ckpt"], map_location=self.device, weights_only=True)
        )
        baseline_model.eval()

        improved_model = ImprovedGCNLinkPrediction(
            in_channels=num_features,
            hidden_channels=64,
            out_channels=64,
            dropout=0.3,
            struct_dim=2,
            struct_dropout=0.2,
            use_adaptive_weight=True,
            use_multilayer=True,
            use_mlp_decoder=True,
            use_local_struct=True,
        ).to(self.device)
        improved_model.load_state_dict(
            torch.load(cfg["improved_ckpt"], map_location=self.device, weights_only=True)
        )
        improved_model.eval()

        x_dev = x_cpu.to(self.device)
        edge_dev = obs_edge_index.to(self.device)
        with torch.no_grad():
            z_baseline = baseline_model.encode(x_dev, edge_dev)
            z_improved = improved_model.encode(x_dev, edge_dev)

        if not torch.isfinite(z_baseline).all() or not torch.isfinite(z_improved).all():
            raise RuntimeError(f"Embedding sinh ra giá trị NaN/Inf cho dataset {key}.")

        x_np = x_cpu.numpy()
        x_norms = np.linalg.norm(x_np, axis=1)
        has_features = x_norms > 1e-12
        presets = self._build_demo_presets(key, degrees, test_pos_by_node)
        lw_t = improved_model.encoder.get_layer_weights()
        layer_weights = (
            [round(float(x), 4) for x in lw_t.detach().cpu().tolist()]
            if lw_t is not None
            else [0.3333, 0.3333, 0.3334]
        )

        return DatasetBundle(
            key=key,
            info=cfg,
            num_nodes=num_nodes,
            num_features=num_features,
            has_features=has_features,
            x_np=x_np,
            x_norms=x_norms,
            x_csr_indptr=None,
            x_csr_indices=None,
            x_csr_values=None,
            y_labels=y_labels,
            neighbors=neighbors,
            degrees=degrees,
            num_observed_edges=num_observed_edges,
            test_pos_set=test_pos_set,
            test_pos_by_node=test_pos_by_node,
            baseline_model=baseline_model,
            improved_model=improved_model,
            z_baseline=z_baseline,
            z_improved=z_improved,
            baseline_params=sum(p.numel() for p in baseline_model.parameters()),
            improved_params=sum(p.numel() for p in improved_model.parameters()),
            load_seconds=round(time.perf_counter() - t0, 3),
            demo_presets=presets,
            loaded_mode="full_checkpoint",
            improved_layer_weights=layer_weights,
        )

    @staticmethod
    def _build_demo_presets(
        key: str,
        degrees: np.ndarray,
        test_pos_by_node: dict[int, set[int]],
    ) -> list[dict]:
        candidates = [
            (nid, int(degrees[nid]), len(hidden_set))
            for nid, hidden_set in test_pos_by_node.items()
            if degrees[nid] >= 1 and len(hidden_set) >= 1
        ]
        if not candidates:
            return []

        if key == "cora":
            low = [c for c in candidates if 1 <= c[1] <= 2 and c[2] >= 2] or [c for c in candidates if 1 <= c[1] <= 2]
            mid = [c for c in candidates if 4 <= c[1] <= 8 and c[2] >= 2] or [c for c in candidates if 3 <= c[1] <= 10]
            high = [c for c in candidates if c[1] >= 15 and c[2] >= 3] or [c for c in candidates if c[1] >= 10]
        else:
            low = [c for c in candidates if 2 <= c[1] <= 8 and c[2] >= 2] or [c for c in candidates if 1 <= c[1] <= 10]
            mid = [c for c in candidates if 20 <= c[1] <= 45 and c[2] >= 5] or [c for c in candidates if 15 <= c[1] <= 60]
            high = [c for c in candidates if 80 <= c[1] <= 180 and c[2] >= 15] or [c for c in candidates if c[1] >= 60]

        presets = []
        used = set()
        specs = [
            ("Ít liên kết (Cold-start)", low),
            ("Kết nối trung bình", mid),
            ("Nút trung tâm (Hub)", high),
        ]
        for label, group in specs:
            group_sorted = sorted(group, key=lambda c: (-c[2], c[0]))
            for nid, deg, hidden_cnt in group_sorted:
                if nid not in used:
                    used.add(nid)
                    presets.append({
                        "node_id": nid,
                        "label": label,
                        "degree": deg,
                        "hidden_test_links": hidden_cnt,
                    })
                    break
        return presets
