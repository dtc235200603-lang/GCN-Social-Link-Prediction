from __future__ import annotations

import copy
import csv
import gc
import io
import math
import random
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from web import config
from src.utils.graph_features import (
    build_adjacency_sets,
    check_no_leakage,
    compute_local_structural_features,
)

if TYPE_CHECKING:
    from src.models.gcn_baseline import GCNLinkPrediction
    from src.models.improved_gcn import ImprovedGCNLinkPrediction

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
ALLOWED_EXTENSIONS = {".csv", ".txt"}
MAX_CUSTOM_NODES = 1000
MAX_CUSTOM_EDGES = 15000
MAX_TRAIN_NODES = 400
MAX_TRAIN_EDGES = 5000
MAX_SESSIONS = 10
MAX_ID_LEN = 40
INVALID_TOKENS = {"", "nan", "none", "null", "na", "n/a"}


@dataclass
class CustomGraphSession:
    graph_id: str
    filename: str
    idx_to_name: list[str]
    name_to_idx: dict[str, int]
    undirected_edges: list[tuple[int, int]]
    neighbors: list[set[int]]
    degrees: np.ndarray
    stats: dict
    cleaning_report: dict
    # Trạng thái Chế độ 2 (Huấn luyện nhanh song song GCN Baseline & Improved GCN)
    trained_model: ImprovedGCNLinkPrediction | None = None
    trained_z: torch.Tensor | None = None
    trained_metrics: dict | None = None
    trained_baseline_model: GCNLinkPrediction | None = None
    trained_z_baseline: torch.Tensor | None = None
    trained_baseline_metrics: dict | None = None


class CustomGraphService:
    """
    Xử lý tải lên, kiểm tra bảo mật & hợp lệ, phân tích cấu trúc, trực quan hóa
    và dự đoán liên kết (Heuristic + tùy chọn Chế độ 2 huấn luyện nhanh Improved GCN)
    cho mạng xã hội tùy chỉnh từ file .CSV / .TXT.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._sessions: dict[str, CustomGraphSession] = {}
        self._session_order: list[str] = []
        self._lock = threading.Lock()

    @staticmethod
    def _validate_filename(filename: str) -> str:
        clean_name = Path(filename or "").name
        if not clean_name:
            raise ValueError("Tên file tải lên không hợp lệ.")
        ext = Path(clean_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Định dạng file '{ext or '(không có đuôi)'}' không được hỗ trợ. "
                "Chỉ chấp nhận file .csv hoặc .txt."
            )
        return clean_name

    @staticmethod
    def _is_valid_node_token(tok: str) -> bool:
        if len(tok) == 0 or len(tok) > MAX_ID_LEN:
            return False
        if tok.lower() in INVALID_TOKENS:
            return False
        # Chặn ký tự điều khiển / HTML nguy hiểm
        if any(ord(ch) < 32 for ch in tok) or any(ch in tok for ch in "<>{}\"'`"):
            return False
        return True

    def parse_and_register(self, filename: str, raw_bytes: bytes) -> dict:
        clean_name = self._validate_filename(filename)

        if not raw_bytes or len(raw_bytes) == 0:
            raise ValueError("File tải lên bị rỗng. Vui lòng chọn file chứa danh sách cạnh (source,target).")
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise ValueError(
                f"Dung lượng file vượt quá giới hạn cho phép ({MAX_FILE_BYTES // (1024 * 1024)} MB)."
            )

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("latin-1")
            except Exception as exc:
                raise ValueError("Không thể đọc nội dung văn bản của file tải lên.") from exc

        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            raise ValueError("File không có dòng dữ liệu cạnh nào hợp lệ.")

        ext = Path(clean_name).suffix.lower()
        raw_pairs: list[tuple[str, str]] = []
        missing_rows = 0
        invalid_id_rows = 0

        if ext == ".csv":
            reader = list(csv.reader(io.StringIO("\n".join(lines))))
            if not reader:
                raise ValueError("File CSV rỗng.")
            header = [c.strip().lower() for c in reader[0]]
            if len(header) < 2:
                raise ValueError("File CSV thiếu cột dữ liệu. Cần ít nhất 2 cột: source,target.")

            # Hỗ trợ header chuẩn source,target (hoặc src,dst / u,v / from,to)
            has_header = False
            src_col, dst_col = 0, 1
            header_pairs = [("source", "target"), ("src", "dst"), ("u", "v"), ("from", "to"), ("node1", "node2")]
            for h_s, h_t in header_pairs:
                if h_s in header and h_t in header:
                    src_col = header.index(h_s)
                    dst_col = header.index(h_t)
                    has_header = True
                    break

            # Nếu dòng đầu trông như chữ tiêu đề sai tên cột -> báo rõ lỗi thiếu cột chuẩn
            if not has_header:
                first_row = reader[0]
                if len(first_row) >= 2 and first_row[0].strip().lower() in {"id", "name", "node", "user", "label"}:
                    raise ValueError(
                        "File CSV thiếu cột bắt buộc 'source' và 'target' (ví dụ: source,target)."
                    )

            data_rows = reader[1:] if has_header else reader
            if not data_rows:
                raise ValueError("File CSV chỉ có dòng tiêu đề, không có dữ liệu cạnh.")

            for row in data_rows:
                if len(row) <= max(src_col, dst_col):
                    missing_rows += 1
                    continue
                u_tok = row[src_col].strip()
                v_tok = row[dst_col].strip()
                if u_tok.lower() in INVALID_TOKENS or v_tok.lower() in INVALID_TOKENS:
                    missing_rows += 1
                    continue
                if not (self._is_valid_node_token(u_tok) and self._is_valid_node_token(v_tok)):
                    invalid_id_rows += 1
                    continue
                raw_pairs.append((u_tok, v_tok))
        else:
            # File .txt: hỗ trợ phân tách bằng dấu phẩy, tab hoặc khoảng trắng
            for idx_line, ln in enumerate(lines):
                parts = [p.strip() for p in (ln.split(",") if "," in ln else ln.split())]
                if idx_line == 0 and len(parts) >= 2 and parts[0].lower() in {"source", "src", "u", "from"}:
                    continue
                if len(parts) < 2:
                    missing_rows += 1
                    continue
                u_tok, v_tok = parts[0], parts[1]
                if u_tok.lower() in INVALID_TOKENS or v_tok.lower() in INVALID_TOKENS:
                    missing_rows += 1
                    continue
                if not (self._is_valid_node_token(u_tok) and self._is_valid_node_token(v_tok)):
                    invalid_id_rows += 1
                    continue
                raw_pairs.append((u_tok, v_tok))

        if not raw_pairs:
            raise ValueError(
                "Không trích xuất được cạnh hợp lệ nào. Vui lòng kiểm tra định dạng hai cột 'source,target'."
            )

        # Ánh xạ tên nút -> chỉ số nguyên liên tục & loại bỏ self-loop + cạnh trùng
        name_to_idx: dict[str, int] = {}
        idx_to_name: list[str] = []
        edge_set: set[tuple[int, int]] = set()
        self_loops = 0
        duplicates = 0

        for u_tok, v_tok in raw_pairs:
            if u_tok == v_tok:
                self_loops += 1
                continue
            if u_tok not in name_to_idx:
                name_to_idx[u_tok] = len(idx_to_name)
                idx_to_name.append(u_tok)
            if v_tok not in name_to_idx:
                name_to_idx[v_tok] = len(idx_to_name)
                idx_to_name.append(v_tok)

            u = name_to_idx[u_tok]
            v = name_to_idx[v_tok]
            edge_key = (min(u, v), max(u, v))
            if edge_key in edge_set:
                duplicates += 1
            else:
                edge_set.add(edge_key)

        num_nodes = len(idx_to_name)
        undirected_edges = sorted(edge_set)
        num_edges = len(undirected_edges)

        if num_nodes < 4 or num_edges < 4:
            raise ValueError(
                f"Đồ thị sau khi làm sạch quá nhỏ ({num_nodes} nút, {num_edges} cạnh). "
                "Cần tối thiểu 4 nút và 4 cạnh hợp lệ để phân tích."
            )
        if num_nodes > MAX_CUSTOM_NODES or num_edges > MAX_CUSTOM_EDGES:
            raise ValueError(
                f"Đồ thị vượt giới hạn xử lý trực tiếp ({num_nodes} nút, {num_edges} cạnh). "
                f"Giới hạn tối đa: {MAX_CUSTOM_NODES} nút và {MAX_CUSTOM_EDGES} cạnh."
            )

        # Phân tích cấu trúc mạng bằng NetworkX
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(undirected_edges)

        neighbors = [set(G.neighbors(i)) for i in range(num_nodes)]
        degrees = np.array([len(s) for s in neighbors], dtype=np.int32)
        components = list(nx.connected_components(G))
        largest_cc = max(len(c) for c in components)

        stats = {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "avg_degree": round(float(degrees.mean()), 4),
            "min_degree": int(degrees.min()),
            "max_degree": int(degrees.max()),
            "density": round(float(nx.density(G)), 5),
            "connected_components": len(components),
            "largest_cc": largest_cc,
            "largest_cc_ratio": round(largest_cc / num_nodes * 100.0, 2),
            "avg_clustering": round(float(nx.average_clustering(G)), 5),
        }

        cleaning_report = {
            "raw_valid_rows": len(raw_pairs),
            "missing_rows_removed": missing_rows,
            "invalid_id_rows_removed": invalid_id_rows,
            "self_loops_removed": self_loops,
            "duplicate_edges_removed": duplicates,
            "final_unique_edges": num_edges,
        }

        graph_id = uuid.uuid4().hex[:12]
        session = CustomGraphSession(
            graph_id=graph_id,
            filename=clean_name,
            idx_to_name=idx_to_name,
            name_to_idx=name_to_idx,
            undirected_edges=undirected_edges,
            neighbors=neighbors,
            degrees=degrees,
            stats=stats,
            cleaning_report=cleaning_report,
        )

        with self._lock:
            self._sessions[graph_id] = session
            self._session_order.append(graph_id)
            while len(self._session_order) > MAX_SESSIONS:
                old_id = self._session_order.pop(0)
                self._sessions.pop(old_id, None)

        can_train_mode2 = (
            num_nodes >= 12
            and num_edges >= 20
            and num_nodes <= MAX_TRAIN_NODES
            and num_edges <= MAX_TRAIN_EDGES
        )

        # Gợi ý nút mặc định có bậc cao vừa phải để hiển thị ngay
        sorted_nodes = sorted(range(num_nodes), key=lambda i: (-int(degrees[i]), idx_to_name[i]))
        default_node = idx_to_name[sorted_nodes[0]]

        return {
            "graph_id": graph_id,
            "filename": clean_name,
            "stats": stats,
            "cleaning_report": cleaning_report,
            "nodes": [
                {"name": idx_to_name[i], "degree": int(degrees[i])}
                for i in sorted_nodes
            ],
            "default_node": default_node,
            "mode1_compatibility": {
                "compatible": False,
                "reason": (
                    "File tải lên chỉ chứa danh sách cạnh (source, target), không có ma trận đặc trưng "
                    "1.433 chiều (Cora) hay 1.406 chiều (SNAP Facebook) và ánh xạ nút của các checkpoint có sẵn. "
                    "Do đó không đưa trực tiếp vào mô hình đã huấn luyện sẵn."
                ),
            },
            "mode2_training": {
                "eligible": can_train_mode2,
                "note": (
                    "Đủ điều kiện huấn luyện nhanh mô hình Improved GCN ngay trên đồ thị này (Chế độ 2)."
                    if can_train_mode2
                    else (
                        f"Để huấn luyện nhanh Improved GCN (chia Train/Val/Test), đồ thị cần từ 12–{MAX_TRAIN_NODES} nút "
                        f"và 20–{MAX_TRAIN_EDGES} cạnh. Bạn vẫn có thể phân tích & dự đoán bằng Heuristic (AA/CN/Jaccard)."
                    )
                ),
            },
        }

    def _get_session(self, graph_id: str) -> CustomGraphSession:
        session = self._sessions.get(graph_id)
        if session is None:
            raise ValueError("Phiên đồ thị tùy chỉnh không tồn tại hoặc đã hết hạn. Hãy tải lại file.")
        return session

    def predict_for_node(
        self,
        graph_id: str,
        node_name: str,
        top_k: int = 10,
    ) -> dict:
        session = self._get_session(graph_id)
        if node_name not in session.name_to_idx:
            raise ValueError(f"Không tìm thấy nút '{node_name}' trong đồ thị đã tải lên.")
        if top_k < 1 or top_k > 30:
            raise ValueError("Top-K phải nằm trong khoảng [1, 30].")

        t0 = time.perf_counter()
        u = session.name_to_idx[node_name]
        existing = session.neighbors[u]
        num_nodes = len(session.idx_to_name)

        candidates = [v for v in range(num_nodes) if v != u and v not in existing]
        if not candidates:
            raise ValueError(f"Nút '{node_name}' đã kết nối với toàn bộ nút còn lại trong đồ thị.")

        effective_k = min(top_k, len(candidates))

        # 1. Tính Heuristic (CN, AA, Jaccard) sạch 100%
        cn_list = []
        aa_list = []
        jc_list = []
        shared_map: dict[int, list[str]] = {}
        for v in candidates:
            shared = sorted(existing & session.neighbors[v])
            cn = len(shared)
            union_len = len(existing | session.neighbors[v])
            jc = (cn / union_len) if union_len > 0 else 0.0
            aa = 0.0
            for w in shared:
                dw = len(session.neighbors[w])
                if dw > 1:
                    aa += 1.0 / math.log(dw)
            cn_list.append(cn)
            aa_list.append(aa)
            jc_list.append(jc)
            shared_map[v] = [session.idx_to_name[w] for w in shared[:10]]

        # 2. Nếu đã huấn luyện Chế độ 2 (Improved GCN + GCN Baseline), suy luận thật từ 2 mô hình mới train
        used_mode = "heuristic_aa"
        gcn_probs: np.ndarray | None = None
        base_probs: np.ndarray | None = None
        if session.trained_model is not None and session.trained_z is not None:
            used_mode = "improved_gcn_custom"
            pair_idx = torch.tensor(
                [[u] * len(candidates), candidates],
                dtype=torch.long,
                device=self.device,
            )
            struct_feats = torch.tensor(
                [[math.log1p(c), math.log1p(a)] for c, a in zip(cn_list, aa_list)],
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                logits = session.trained_model.decode(
                    session.trained_z, pair_idx, local_struct_feats=struct_feats
                )
                gcn_probs = torch.sigmoid(logits).cpu().numpy()
                if session.trained_baseline_model is not None and session.trained_z_baseline is not None:
                    b_logits = session.trained_baseline_model.decode(session.trained_z_baseline, pair_idx)
                    base_probs = torch.sigmoid(b_logits).cpu().numpy()

        # Xếp hạng ứng viên
        if gcn_probs is not None:
            order = np.argsort(-gcn_probs)
        else:
            # Sắp xếp ưu tiên Adamic-Adar -> CN -> Jaccard
            order = sorted(
                range(len(candidates)),
                key=lambda i: (-aa_list[i], -cn_list[i], -jc_list[i], session.idx_to_name[candidates[i]]),
            )

        recommendations = []
        for rank_idx, pos in enumerate(order[:effective_k], start=1):
            v = candidates[int(pos)]
            rec = {
                "rank": rank_idx,
                "node_name": session.idx_to_name[v],
                "degree": int(session.degrees[v]),
                "common_neighbors": int(cn_list[int(pos)]),
                "adamic_adar": round(float(aa_list[int(pos)]), 4),
                "jaccard": round(float(jc_list[int(pos)]), 4),
                "shared_neighbors": shared_map[v],
                "improved_prob": round(float(gcn_probs[int(pos)]), 4) if gcn_probs is not None else None,
                "baseline_prob": round(float(base_probs[int(pos)]), 4) if base_probs is not None else None,
            }
            recommendations.append(rec)

        # 3. Tạo dữ liệu trực quan hóa Cytoscape.js
        cy_graph = self._build_custom_cytoscape(session, u, recommendations)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "graph_id": graph_id,
            "filename": session.filename,
            "mode_used": used_mode,
            "trained_metrics": session.trained_metrics,
            "baseline_metrics": session.trained_baseline_metrics,
            "selected_node": {
                "name": node_name,
                "degree": int(session.degrees[u]),
                "neighbors": [session.idx_to_name[w] for w in sorted(existing)[:30]],
            },
            "recommendations": recommendations,
            "subgraph": cy_graph,
            "inference_ms": elapsed_ms,
        }

    @staticmethod
    def _build_custom_cytoscape(
        session: CustomGraphSession,
        source_idx: int,
        recommendations: list[dict],
    ) -> dict:
        """
        Nếu đồ thị <= 65 nút: vẽ toàn bộ đồ thị (tô nổi nút chọn, bạn chung & gợi ý).
        Nếu đồ thị > 65 nút: vẽ đồ thị con lân cận quanh nút chọn để đảm bảo mượt.
        """
        num_nodes = len(session.idx_to_name)
        existing = session.neighbors[source_idx]
        rec_name_to_item = {r["node_name"]: r for r in recommendations}
        rec_indices = {session.name_to_idx[r["node_name"]] for r in recommendations}

        mutual_indices: set[int] = set()
        for r in recommendations:
            for m_name in r["shared_neighbors"]:
                m_idx = session.name_to_idx[m_name]
                if m_idx in existing:
                    mutual_indices.add(m_idx)

        show_full = num_nodes <= 65
        if show_full:
            visible_nodes = set(range(num_nodes))
            note = f"Đang hiển thị toàn bộ đồ thị ({num_nodes} nút, {len(session.undirected_edges)} cạnh) kèm Top-{len(recommendations)} liên kết gợi ý."
        else:
            shown_neigh = sorted(mutual_indices, key=lambda n: -int(session.degrees[n]))[:25]
            rem = max(0, 25 - len(shown_neigh))
            other_n = sorted(existing - set(shown_neigh) - rec_indices, key=lambda n: -int(session.degrees[n]))[:rem]
            visible_nodes = {source_idx} | set(shown_neigh) | set(other_n) | rec_indices
            note = (
                f"Đồ thị có {num_nodes} nút — đang hiển thị vùng lân cận quanh '{session.idx_to_name[source_idx]}' "
                f"cùng Top-{len(recommendations)} nút gợi ý để giữ mượt."
            )

        nodes = []
        for idx in sorted(visible_nodes):
            name = session.idx_to_name[idx]
            if idx == source_idx:
                role = "selected"
            elif idx in rec_indices:
                role = "recommended"
            elif idx in mutual_indices:
                role = "mutual"
            elif idx in existing:
                role = "neighbor"
            else:
                role = "other"

            node_data = {
                "id": name,
                "label": name,
                "role": role,
                "degree": int(session.degrees[idx]),
            }
            if name in rec_name_to_item:
                r = rec_name_to_item[name]
                node_data["improved_prob"] = r["improved_prob"]
                node_data["adamic_adar"] = r["adamic_adar"]
                node_data["common_neighbors"] = r["common_neighbors"]
            nodes.append({"data": node_data})

        edges = []
        for a, b in session.undirected_edges:
            if a in visible_nodes and b in visible_nodes:
                na, nb = session.idx_to_name[a], session.idx_to_name[b]
                is_bridge = (a in mutual_indices and b in rec_indices) or (b in mutual_indices and a in rec_indices)
                edges.append({
                    "data": {
                        "id": f"ce_{a}_{b}",
                        "source": na,
                        "target": nb,
                        "edge_type": "bridge" if is_bridge else "existing",
                    }
                })

        src_name = session.idx_to_name[source_idx]
        for r in recommendations:
            lbl = (
                f"{r['improved_prob'] * 100:.1f}%"
                if r["improved_prob"] is not None
                else f"AA={r['adamic_adar']:.2f}"
            )
            edges.append({
                "data": {
                    "id": f"cp_{src_name}_{r['node_name']}",
                    "source": src_name,
                    "target": r["node_name"],
                    "edge_type": "predicted",
                    "label": lbl,
                }
            })

        return {"nodes": nodes, "edges": edges, "note": note}

    @staticmethod
    def _build_leak_free_structural_features(
        edge_index: torch.Tensor,
        num_nodes: int,
        feat_dim: int = 16,
    ) -> torch.Tensor:
        """
        Tạo ma trận đặc trưng cấu trúc 16 chiều CHỈ từ tập cạnh đầu vào (train_edge_index),
        bảo đảm không rò rỉ dữ liệu từ tập Val/Test.
        """
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        src_l = edge_index[0].tolist()
        dst_l = edge_index[1].tolist()
        G.add_edges_from((u, v) for u, v in zip(src_l, dst_l) if u != v)

        deg = np.array([G.degree(i) for i in range(num_nodes)], dtype=np.float32)
        max_deg = max(float(deg.max()), 1.0)
        clust = nx.clustering(G)
        pr = nx.pagerank(G, max_iter=50)
        avg_ndeg = nx.average_neighbor_degree(G)

        base_feats = np.zeros((num_nodes, 5), dtype=np.float32)
        for i in range(num_nodes):
            base_feats[i, 0] = deg[i] / max_deg
            base_feats[i, 1] = math.log1p(deg[i]) / math.log1p(max_deg)
            base_feats[i, 2] = float(clust[i])
            base_feats[i, 3] = float(pr[i]) * num_nodes
            base_feats[i, 4] = float(avg_ndeg[i]) / max_deg

        # Bổ sung tọa độ phổ (SVD chuẩn hóa của ma trận kề train) cho đủ feat_dim chiều
        spectral_dim = feat_dim - base_feats.shape[1]
        adj = nx.to_numpy_array(G, nodelist=range(num_nodes), dtype=np.float32)
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
        norm_adj = (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
        u_mat, s_vals, _ = np.linalg.svd(norm_adj, full_matrices=False)
        k = min(spectral_dim, u_mat.shape[1])
        spec = np.zeros((num_nodes, spectral_dim), dtype=np.float32)
        spec[:, :k] = u_mat[:, :k] * np.sqrt(np.maximum(s_vals[:k], 0.0))[None, :]

        feats = np.concatenate([base_feats, spec], axis=1)
        return torch.from_numpy(feats)

    def train_improved_gcn_mode2(self, graph_id: str) -> dict:
        """
        Chế độ 2 (Mục 7.D): Huấn luyện nhanh mô hình Improved GCN đúng quy trình
        (chia Train/Val/Test, Negative Sampling, kiểm tra không Data Leakage,
        Early Stopping theo Val AUC và đánh giá trên Test độc lập).
        """
        if not config.ENABLE_MODE2_TRAINING:
            raise ValueError(
                "Chế độ 2 (huấn luyện trực tuyến Improved GCN) đang được tắt bởi cấu hình máy chủ (ENABLE_MODE2_TRAINING=0) "
                "để tối ưu RAM. Chế độ phân tích cấu trúc (Adamic-Adar / CN / Jaccard) vẫn hoạt động bình thường."
            )

        session = self._get_session(graph_id)
        num_nodes = len(session.idx_to_name)
        num_edges = len(session.undirected_edges)

        if num_nodes < 12 or num_edges < 20:
            raise ValueError("Đồ thị quá nhỏ để chia Train/Val/Test (cần ít nhất 12 nút và 20 cạnh).")
        if num_nodes > MAX_TRAIN_NODES or num_edges > MAX_TRAIN_EDGES:
            raise ValueError(
                f"Đồ thị vượt giới hạn huấn luyện trực tuyến ({MAX_TRAIN_NODES} nút, {MAX_TRAIN_EDGES} cạnh)."
            )

        # Nạp lười (lazy-import) để server khởi động cực nhanh và tiết kiệm RAM trên Render 512MB
        try:
            from sklearn.metrics import (
                average_precision_score,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )
            from torch_geometric.data import Data
            from torch_geometric.transforms import RandomLinkSplit
            from torch_geometric.utils import to_undirected
            from src.models.gcn_baseline import GCNLinkPrediction
            from src.models.improved_gcn import ImprovedGCNLinkPrediction
        except ImportError as exc:
            raise ValueError(
                "Môi trường máy chủ hiện chạy chế độ siêu nhẹ (chưa cài PyTorch Geometric) nên không hỗ trợ huấn luyện Chế độ 2."
            ) from exc

        t0 = time.perf_counter()
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        src = [u for u, _ in session.undirected_edges]
        dst = [v for _, v in session.undirected_edges]
        full_edge_index = to_undirected(torch.tensor([src, dst], dtype=torch.long), num_nodes=num_nodes)

        # Tạo Data tạm để chia cạnh trước, sau đó mới trích xuất đặc trưng CHỈ từ train_edge_index
        dummy_data = Data(x=torch.zeros((num_nodes, 1)), edge_index=full_edge_index, num_nodes=num_nodes)
        splitter = RandomLinkSplit(
            num_val=0.1,
            num_test=0.2,
            is_undirected=True,
            add_negative_train_samples=True,
            neg_sampling_ratio=1.0,
        )
        train_data, val_data, test_data = splitter(dummy_data)

        # Kiểm tra chống Data Leakage
        val_leak = check_no_leakage(
            build_adjacency_sets(val_data.edge_index, num_nodes),
            val_data.edge_label_index,
            val_data.edge_label,
        )
        test_leak = check_no_leakage(
            build_adjacency_sets(test_data.edge_index, num_nodes),
            test_data.edge_label_index,
            test_data.edge_label,
        )
        if val_leak > 0 or test_leak > 0:
            raise RuntimeError(f"Phát hiện Data Leakage khi chia đồ thị tùy chỉnh ({val_leak}/{test_leak}).")

        # Trích xuất đặc trưng 16 chiều không rò rỉ từ train_edge_index
        x_feat = self._build_leak_free_structural_features(train_data.edge_index, num_nodes, feat_dim=16).to(self.device)

        train_struct = compute_local_structural_features(
            train_data.edge_index, train_data.edge_label_index, num_nodes
        ).to(self.device)
        val_struct = compute_local_structural_features(
            val_data.edge_index, val_data.edge_label_index, num_nodes
        ).to(self.device)
        test_struct = compute_local_structural_features(
            test_data.edge_index, test_data.edge_label_index, num_nodes
        ).to(self.device)

        full_ei_dev = full_edge_index.to(self.device)
        criterion = nn.BCEWithLogitsLoss()

        train_ei = train_data.edge_index.to(self.device)
        train_eli = train_data.edge_label_index.to(self.device)
        train_el = train_data.edge_label.float().to(self.device)

        val_ei = val_data.edge_index.to(self.device)
        val_eli = val_data.edge_label_index.to(self.device)
        val_y = val_data.edge_label.cpu().numpy().astype(int)

        test_ei = test_data.edge_index.to(self.device)
        test_eli = test_data.edge_label_index.to(self.device)
        test_y = test_data.edge_label.cpu().numpy().astype(int)

        # ---- 1. Huấn luyện đối chứng GCN Baseline trên CÙNG tập chia Train/Val/Test ----
        torch.manual_seed(42)
        base_model = GCNLinkPrediction(
            in_channels=16, hidden_channels=32, out_channels=32, dropout=0.2
        ).to(self.device)
        base_opt = torch.optim.Adam(base_model.parameters(), lr=0.01, weight_decay=5e-4)

        b_best_val = -1.0
        b_best_ep = 1
        b_best_state = copy.deepcopy(base_model.state_dict())
        b_pat = 0
        for epoch in range(1, 71):
            base_model.train()
            base_opt.zero_grad()
            logits = base_model(x_feat, train_ei, train_eli)
            loss = criterion(logits, train_el)
            loss.backward()
            base_opt.step()

            base_model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(base_model(x_feat, val_ei, val_eli)).cpu().numpy()
            va = roc_auc_score(val_y, vp) if len(np.unique(val_y)) > 1 else 0.5
            if va > b_best_val:
                b_best_val = va
                b_best_ep = epoch
                b_pat = 0
                b_best_state = copy.deepcopy(base_model.state_dict())
            else:
                b_pat += 1
                if b_pat >= 15:
                    break

        base_model.load_state_dict(b_best_state)
        base_model.eval()
        with torch.no_grad():
            base_test_probs = torch.sigmoid(base_model(x_feat, test_ei, test_eli)).cpu().numpy()
            z_base_full = base_model.encode(x_feat, full_ei_dev)
        base_pred_bin = (base_test_probs >= 0.5).astype(int)
        baseline_metrics = {
            "val_auc": round(float(b_best_val), 4),
            "test_auc": round(float(roc_auc_score(test_y, base_test_probs)) if len(np.unique(test_y)) > 1 else 0.5, 4),
            "test_ap": round(float(average_precision_score(test_y, base_test_probs)) if len(np.unique(test_y)) > 1 else 0.5, 4),
            "test_precision": round(float(precision_score(test_y, base_pred_bin, zero_division=0)), 4),
            "test_recall": round(float(recall_score(test_y, base_pred_bin, zero_division=0)), 4),
            "test_f1": round(float(f1_score(test_y, base_pred_bin, zero_division=0)), 4),
            "best_epoch": b_best_ep,
            "params": sum(p.numel() for p in base_model.parameters()),
        }

        # ---- 2. Huấn luyện Improved GCN (3 khối cải tiến) trên CÙNG tập chia ----
        torch.manual_seed(42)
        model = ImprovedGCNLinkPrediction(
            in_channels=16,
            hidden_channels=32,
            out_channels=32,
            dropout=0.2,
            struct_dim=2,
            struct_dropout=0.15,
            use_adaptive_weight=True,
            use_multilayer=True,
            use_mlp_decoder=True,
            use_local_struct=True,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

        best_val_auc = -1.0
        best_epoch = 1
        best_state = copy.deepcopy(model.state_dict())
        patience = 15
        patience_cnt = 0

        for epoch in range(1, 71):
            model.train()
            optimizer.zero_grad()
            logits = model(x_feat, train_ei, train_eli, local_struct_feats=train_struct)
            loss = criterion(logits, train_el)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(
                    model(x_feat, val_ei, val_eli, local_struct_feats=val_struct)
                ).cpu().numpy()
            val_auc = roc_auc_score(val_y, val_probs) if len(np.unique(val_y)) > 1 else 0.5
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                patience_cnt = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                patience_cnt += 1
                if patience_cnt >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_probs = torch.sigmoid(
                model(x_feat, test_ei, test_eli, local_struct_feats=test_struct)
            ).cpu().numpy()
            # Tính embedding trên toàn bộ đồ thị đã tải để phục vụ gợi ý cho người dùng
            z_full = model.encode(x_feat, full_ei_dev)

        imp_pred_bin = (test_probs >= 0.5).astype(int)
        test_auc = float(roc_auc_score(test_y, test_probs)) if len(np.unique(test_y)) > 1 else 0.5
        test_ap = float(average_precision_score(test_y, test_probs)) if len(np.unique(test_y)) > 1 else 0.5
        test_prec = float(precision_score(test_y, imp_pred_bin, zero_division=0))
        test_rec = float(recall_score(test_y, imp_pred_bin, zero_division=0))
        test_f1 = float(f1_score(test_y, imp_pred_bin, zero_division=0))
        elapsed_sec = round(time.perf_counter() - t0, 2)

        metrics = {
            "val_auc": round(float(best_val_auc), 4),
            "test_auc": round(test_auc, 4),
            "test_ap": round(test_ap, 4),
            "test_precision": round(test_prec, 4),
            "test_recall": round(test_rec, 4),
            "test_f1": round(test_f1, 4),
            "best_epoch": best_epoch,
            "train_pairs": int(len(train_el)),
            "val_pairs": int(len(val_y)),
            "test_pairs": int(len(test_y)),
            "data_leakage": 0,
            "train_seconds": elapsed_sec,
            "params": sum(p.numel() for p in model.parameters()),
        }

        session.trained_model = model
        session.trained_z = z_full
        session.trained_metrics = metrics
        session.trained_baseline_model = base_model
        session.trained_z_baseline = z_base_full
        session.trained_baseline_metrics = baseline_metrics
        gc.collect()
        return {"graph_id": graph_id, "metrics": metrics, "baseline_metrics": baseline_metrics}

