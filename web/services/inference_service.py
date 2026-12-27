import math
import random
import time

import numpy as np
import torch

from web.services.model_manager import CORA_CLASS_NAMES, DatasetBundle, ModelManager


class InferenceService:
    """
    Dịch vụ suy luận dự đoán liên kết cho từng nút (Top-K) và từng cặp nút (u, v),
    so sánh trực tiếp GCN Baseline vs Improved GCN kèm thông tin cấu trúc hỗ trợ giải thích.
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self.manager = model_manager

    @staticmethod
    def _compute_cn_aa_for_source(
        bundle: DatasetBundle,
        source_id: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Tính chính xác Common Neighbors và Adamic-Adar từ source_id đến toàn bộ num_nodes nút
        dựa trên đồ thị quan sát (test_edge_index). Chính xác 100% theo công thức định nghĩa,
        nhưng chỉ duyệt các hàng xóm bậc 2 nên chạy dưới 1-2 mili-giây.
        """
        cn = np.zeros(bundle.num_nodes, dtype=np.float32)
        aa = np.zeros(bundle.num_nodes, dtype=np.float32)
        neighbors = bundle.neighbors

        for w in neighbors[source_id]:
            deg_w = len(neighbors[w])
            inv_log = (1.0 / math.log(deg_w)) if deg_w > 1 else 0.0
            for v in neighbors[w]:
                if v != source_id:
                    cn[v] += 1.0
                    aa[v] += inv_log

        return cn, aa

    @staticmethod
    def _safe_cosine(bundle: DatasetBundle, u: int, v: int) -> float | None:
        return bundle.safe_cosine(u, v)

    @staticmethod
    def _node_topic(bundle: DatasetBundle, node_id: int) -> str | None:
        if bundle.y_labels is None:
            return None
        cls_id = int(bundle.y_labels[node_id])
        if 0 <= cls_id < len(CORA_CLASS_NAMES):
            return CORA_CLASS_NAMES[cls_id]
        return f"Class {cls_id}"

    def get_random_node(self, dataset_key: str) -> dict:
        bundle = self.manager.get_bundle(dataset_key)
        non_isolated = np.where(bundle.degrees >= 1)[0]
        chosen = int(random.choice(non_isolated)) if len(non_isolated) > 0 else 0
        return {
            "dataset": bundle.key,
            "node_id": chosen,
            "degree": int(bundle.degrees[chosen]),
            "topic": self._node_topic(bundle, chosen),
        }

    def predict_for_node(
        self,
        dataset_key: str,
        node_id: int,
        top_k: int = 10,
        max_neighbors_viz: int = 28,
    ) -> dict:
        bundle = self.manager.get_bundle(dataset_key)

        if node_id < 0 or node_id >= bundle.num_nodes:
            raise ValueError(f"ID nút phải nằm trong khoảng [0, {bundle.num_nodes - 1}].")
        if top_k < 1 or top_k > 30:
            raise ValueError("Top-K phải nằm trong khoảng [1, 30].")

        t0 = time.perf_counter()

        existing_neighbors = bundle.neighbors[node_id]
        # Loại tuyệt đối chính nút đang chọn (không self-loop) và toàn bộ cạnh đã tồn tại
        excluded = existing_neighbors | {node_id}
        candidates = np.array(
            [v for v in range(bundle.num_nodes) if v not in excluded],
            dtype=np.int64,
        )
        if len(candidates) == 0:
            raise ValueError(f"Nút {node_id} đã kết nối với toàn bộ đồ thị, không còn ứng viên nào.")

        effective_k = min(top_k, len(candidates))

        # 1. Tính CN, AA chính xác cho mọi ứng viên
        cn_all, aa_all = self._compute_cn_aa_for_source(bundle, node_id)
        cand_cn = cn_all[candidates]
        cand_aa = aa_all[candidates]
        cand_struct = torch.tensor(
            np.stack([np.log1p(cand_cn), np.log1p(cand_aa)], axis=1),
            dtype=torch.float32,
            device=self.manager.device,
        )

        # 2. Chạy bước decode trên embeddings đã cache (giữ nguyên 100% toán học mô hình)
        src_tensor = torch.full((len(candidates),), node_id, dtype=torch.long, device=self.manager.device)
        dst_tensor = torch.from_numpy(candidates).to(self.manager.device)
        pair_index = torch.stack([src_tensor, dst_tensor], dim=0)

        with torch.no_grad():
            base_logits = bundle.decode_baseline(pair_index)
            imp_logits = bundle.decode_improved(pair_index, local_struct_feats=cand_struct)
            base_probs = torch.sigmoid(base_logits).cpu().numpy()
            imp_probs = torch.sigmoid(imp_logits).cpu().numpy()

        if not (np.isfinite(base_probs).all() and np.isfinite(imp_probs).all()):
            raise RuntimeError("Phát hiện giá trị NaN/Inf trong điểm dự đoán.")

        # 3. Xếp hạng đầy đủ cho cả 2 mô hình để tính chênh lệch thứ hạng (rank difference)
        imp_order = np.argsort(-imp_probs)
        base_order = np.argsort(-base_probs)

        imp_rank_of_idx = np.empty(len(candidates), dtype=np.int32)
        imp_rank_of_idx[imp_order] = np.arange(1, len(candidates) + 1)

        base_rank_of_idx = np.empty(len(candidates), dtype=np.int32)
        base_rank_of_idx[base_order] = np.arange(1, len(candidates) + 1)

        hidden_targets = bundle.test_pos_by_node.get(node_id, set())

        def build_item(cand_pos: int) -> dict:
            target_id = int(candidates[cand_pos])
            shared = sorted(existing_neighbors & bundle.neighbors[target_id])
            imp_p = float(imp_probs[cand_pos])
            base_p = float(base_probs[cand_pos])
            imp_r = int(imp_rank_of_idx[cand_pos])
            base_r = int(base_rank_of_idx[cand_pos])
            return {
                "node_id": target_id,
                "degree": int(bundle.degrees[target_id]),
                "topic": self._node_topic(bundle, target_id),
                "improved_prob": round(imp_p, 4),
                "baseline_prob": round(base_p, 4),
                "prob_diff": round(imp_p - base_p, 4),
                "improved_rank": imp_r,
                "baseline_rank": base_r,
                "rank_diff": base_r - imp_r,  # Dương nghĩa là Improved GCN xếp hạng cao hơn Baseline
                "common_neighbors": int(cand_cn[cand_pos]),
                "adamic_adar": round(float(cand_aa[cand_pos]), 4),
                "feature_cosine": self._safe_cosine(bundle, node_id, target_id),
                "shared_neighbor_ids": shared[:12],
                "in_hidden_test": target_id in hidden_targets,
            }

        top_improved = [build_item(int(idx)) for idx in imp_order[:effective_k]]
        top_baseline = [build_item(int(idx)) for idx in base_order[:effective_k]]

        imp_set = {item["node_id"] for item in top_improved}
        base_set = {item["node_id"] for item in top_baseline}
        both_ids = sorted(imp_set & base_set)
        only_imp_ids = sorted(imp_set - base_set)
        only_base_ids = sorted(base_set - imp_set)

        # 4. Xây dựng đồ thị con lân cận (ego-subgraph) tối ưu cho Cytoscape.js
        subgraph = self._build_ego_subgraph(
            bundle=bundle,
            source_id=node_id,
            top_improved=top_improved,
            max_neighbors_viz=max_neighbors_viz,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "dataset": bundle.key,
            "dataset_name": bundle.info["name"],
            "node_label": bundle.info["node_label"],
            "inference_ms": elapsed_ms,
            "selected_node": {
                "node_id": node_id,
                "degree": int(bundle.degrees[node_id]),
                "topic": self._node_topic(bundle, node_id),
                "has_features": bool(bundle.has_features[node_id]),
                "hidden_test_count": len(hidden_targets),
                "neighbor_ids_preview": sorted(existing_neighbors)[:25],
            },
            "top_k": effective_k,
            "recommendations_improved": top_improved,
            "recommendations_baseline": top_baseline,
            "comparison": {
                "both_count": len(both_ids),
                "only_improved_count": len(only_imp_ids),
                "only_baseline_count": len(only_base_ids),
                "both_ids": both_ids,
                "only_improved_ids": only_imp_ids,
                "only_baseline_ids": only_base_ids,
                "improved_hidden_hits": sum(1 for x in top_improved if x["in_hidden_test"]),
                "baseline_hidden_hits": sum(1 for x in top_baseline if x["in_hidden_test"]),
            },
            "subgraph": subgraph,
            "model_internals": {
                "layer_weights": bundle.improved_layer_weights,
            },
            "observation_note": (
                f"Đồ thị đầu vào gồm {bundle.num_observed_edges:,} cạnh quan sát (80% Train + Validation, "
                "không rò rỉ tập Test). Nhãn 'Khớp tập Test ẩn' chỉ dùng để đối chiếu sau suy luận."
            ),
        }

    def _build_ego_subgraph(
        self,
        bundle: DatasetBundle,
        source_id: int,
        top_improved: list[dict],
        max_neighbors_viz: int,
    ) -> dict:
        """
        Tạo dữ liệu nodes & edges cho Cytoscape.js:
        - Nút trung tâm (selected)
        - Các bạn chung cầu nối với danh sách Top-K gợi ý (mutual)
        - Các bạn hiện tại còn lại (neighbor), giới hạn hợp lý để không treo trình duyệt
        - Các nút được Improved GCN gợi ý (recommended) nối bằng cạnh dự đoán nét đứt
        """
        existing = bundle.neighbors[source_id]
        rec_ids = [item["node_id"] for item in top_improved]
        rec_id_set = set(rec_ids)

        # Ưu tiên giữ các bạn chung cầu nối với các nút gợi ý trước
        mutual_set: set[int] = set()
        for item in top_improved:
            for m in item["shared_neighbor_ids"]:
                if m in existing:
                    mutual_set.add(m)

        mutual_list = sorted(mutual_set, key=lambda n: -int(bundle.degrees[n]))[: max_neighbors_viz]
        remaining_slots = max(0, max_neighbors_viz - len(mutual_list))
        other_neighbors = sorted(
            existing - set(mutual_list) - rec_id_set,
            key=lambda n: -int(bundle.degrees[n]),
        )[:remaining_slots]

        shown_neighbors = set(mutual_list) | set(other_neighbors)
        nodes = []
        edges = []

        def add_node(nid: int, role: str, extra: dict | None = None) -> None:
            payload = {
                "id": str(nid),
                "node_id": nid,
                "label": f"#{nid}",
                "role": role,
                "degree": int(bundle.degrees[nid]),
                "topic": self._node_topic(bundle, nid),
            }
            if extra:
                payload.update(extra)
            nodes.append({"data": payload})

        add_node(source_id, "selected")
        for nid in mutual_list:
            add_node(nid, "mutual")
        for nid in other_neighbors:
            add_node(nid, "neighbor")
        for item in top_improved:
            add_node(
                item["node_id"],
                "recommended",
                {
                    "improved_prob": item["improved_prob"],
                    "baseline_prob": item["baseline_prob"],
                    "common_neighbors": item["common_neighbors"],
                    "in_hidden_test": item["in_hidden_test"],
                },
            )

        # Cạnh hiện có từ nút trung tâm đến bạn bè được hiển thị
        seen_edges: set[tuple[int, int, str]] = set()
        for nid in shown_neighbors:
            key = (min(source_id, nid), max(source_id, nid), "existing")
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({
                    "data": {
                        "id": f"e_{source_id}_{nid}",
                        "source": str(source_id),
                        "target": str(nid),
                        "edge_type": "existing",
                    }
                })

        # Cạnh cầu nối từ bạn chung tới nút gợi ý + cạnh dự đoán nét đứt từ nút trung tâm tới nút gợi ý
        for item in top_improved:
            tid = item["node_id"]
            edges.append({
                "data": {
                    "id": f"p_{source_id}_{tid}",
                    "source": str(source_id),
                    "target": str(tid),
                    "edge_type": "predicted",
                    "prob": item["improved_prob"],
                    "label": f"{item['improved_prob'] * 100:.1f}%",
                    "in_hidden_test": item["in_hidden_test"],
                }
            })
            for m in item["shared_neighbor_ids"]:
                if m in shown_neighbors:
                    key = (min(m, tid), max(m, tid), "bridge")
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append({
                            "data": {
                                "id": f"b_{m}_{tid}",
                                "source": str(m),
                                "target": str(tid),
                                "edge_type": "bridge",
                            }
                        })

        total_deg = len(existing)
        if total_deg > len(shown_neighbors):
            note = (
                f"Đang hiển thị vùng lân cận tiêu biểu gồm {len(shown_neighbors)}/{total_deg} "
                f"kết nối hiện có (ưu tiên bạn chung cầu nối) và Top-{len(top_improved)} nút gợi ý "
                "nhằm đảm bảo mượt trên trình duyệt."
            )
        else:
            note = (
                f"Đang hiển thị toàn bộ {total_deg} kết nối hiện có của nút #{source_id} "
                f"cùng Top-{len(top_improved)} liên kết tiềm năng."
            )

        return {
            "nodes": nodes,
            "edges": edges,
            "shown_neighbors": len(shown_neighbors),
            "total_neighbors": total_deg,
            "note": note,
        }

    def predict_pair(self, dataset_key: str, u: int, v: int) -> dict:
        bundle = self.manager.get_bundle(dataset_key)
        if u < 0 or u >= bundle.num_nodes or v < 0 or v >= bundle.num_nodes:
            raise ValueError(f"ID nút u và v phải nằm trong khoảng [0, {bundle.num_nodes - 1}].")
        if u == v:
            raise ValueError("Không thể dự đoán liên kết cho cùng một nút (self-loop: u == v).")

        t0 = time.perf_counter()

        nu = bundle.neighbors[u]
        nv = bundle.neighbors[v]
        already_connected = v in nu
        in_hidden_test = (min(u, v), max(u, v)) in bundle.test_pos_set

        shared = sorted(nu & nv)
        cn = len(shared)
        union_size = len(nu | nv)
        jaccard = (cn / union_size) if union_size > 0 else 0.0
        aa = 0.0
        for w in shared:
            deg_w = len(bundle.neighbors[w])
            if deg_w > 1:
                aa += 1.0 / math.log(deg_w)

        pair_idx = torch.tensor([[u], [v]], dtype=torch.long, device=self.manager.device)
        struct_feat = torch.tensor(
            [[math.log1p(cn), math.log1p(aa)]],
            dtype=torch.float32,
            device=self.manager.device,
        )

        with torch.no_grad():
            base_prob = float(torch.sigmoid(bundle.decode_baseline(pair_idx)).item())
            imp_prob = float(
                torch.sigmoid(bundle.decode_improved(pair_idx, local_struct_feats=struct_feat)).item()
            )

        if not (math.isfinite(base_prob) and math.isfinite(imp_prob)):
            raise RuntimeError("Phát hiện giá trị NaN/Inf khi dự đoán cặp nút.")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cos_val = self._safe_cosine(bundle, u, v)
        diff = imp_prob - base_prob

        # Tạo câu giải thích ngắn gọn dựa hoàn toàn trên dữ liệu thật của cặp nút (u, v)
        if diff >= 0.08:
            if cn > 0:
                expl = (
                    f"Improved GCN tự tin hơn GCN Baseline +{diff*100:.1f}% nhờ kết hợp {cn} bạn chung "
                    f"(AA={aa:.2f}) và bộ giải mã phi tuyến Hadamard-MLP."
                )
            elif cos_val is not None and cos_val >= 0.15:
                expl = (
                    f"Dù chưa có bạn chung (CN=0), Improved GCN vẫn đánh giá cao hơn +{diff*100:.1f}% "
                    f"nhờ giữ biểu diễn 0-hop/đa tầng và độ tương đồng hồ sơ ({cos_val*100:.1f}%)."
                )
            else:
                expl = (
                    f"Improved GCN tự tin hơn +{diff*100:.1f}% nhờ biểu diễn đa tầng 0/1/2-hop "
                    f"và trọng số cạnh thích nghi trên vùng lân cận."
                )
        elif diff <= -0.08:
            if cn == 0:
                expl = (
                    f"Improved GCN thận trọng hơn GCN Baseline {diff*100:.1f}% (giúp giảm dự đoán dương tính giả FP) "
                    f"do 2 nút chưa có bạn chung (CN=0) và tương đồng hồ sơ thấp"
                    + (f" ({cos_val*100:.1f}%)." if cos_val is not None else ".")
                )
            else:
                expl = (
                    f"Improved GCN thận trọng hơn {diff*100:.1f}% so với Dot Product của GCN Baseline "
                    f"nhờ bộ giải mã Hadamard-MLP cân bằng cả khác biệt |z_u - z_v|."
                )
        else:
            expl = (
                f"Cả 2 mô hình đồng thuận cao (chênh lệch chỉ {abs(diff)*100:.1f}%), "
                f"với CN={cn}, AA={aa:.2f}"
                + (f", Cosine={cos_val*100:.1f}%." if cos_val is not None else ".")
            )

        return {
            "dataset": bundle.key,
            "u": {
                "node_id": u,
                "degree": int(bundle.degrees[u]),
                "topic": self._node_topic(bundle, u),
                "has_features": bool(bundle.has_features[u]),
            },
            "v": {
                "node_id": v,
                "degree": int(bundle.degrees[v]),
                "topic": self._node_topic(bundle, v),
                "has_features": bool(bundle.has_features[v]),
            },
            "already_connected": already_connected,
            "in_hidden_test": in_hidden_test,
            "baseline_prob": round(base_prob, 4),
            "improved_prob": round(imp_prob, 4),
            "prob_diff": round(diff, 4),
            "baseline_label": 1 if base_prob >= 0.5 else 0,
            "improved_label": 1 if imp_prob >= 0.5 else 0,
            "structural_info": {
                "common_neighbors": cn,
                "adamic_adar": round(aa, 4),
                "jaccard": round(jaccard, 4),
                "feature_cosine": cos_val,
                "shared_neighbor_ids": shared[:15],
            },
            "explanation_summary": expl,
            "inference_ms": elapsed_ms,
        }

