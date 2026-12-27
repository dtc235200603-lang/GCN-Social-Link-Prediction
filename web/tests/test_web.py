r"""
Kiểm thử tự động Backend FastAPI, tích hợp mô hình AI thật và tính nhất quán số liệu (PI 4.2).
Chạy bằng lệnh:
    .\.venv\Scripts\python.exe -u web/tests/test_web.py
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.app import app, model_manager
from web.services.inference_service import InferenceService
from web.services.model_manager import ModelManager
from src.utils.graph_features import compute_local_structural_features

client = TestClient(app)


def test_health_and_datasets():
    res = client.get("/api/health")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["status"] == "ok"
    keys = {d["key"] for d in data["datasets"]}
    assert keys == {"cora", "facebook"}
    assert all(d["available"] for d in data["datasets"])
    print("[PASS] /api/health & danh sách 2 dataset Cora + SNAP Facebook")


def test_consistency_with_research_results():
    """Xác minh embedding cache trong ModelManager cho ra ĐÚNG AUC thực nghiệm của Cora."""
    bundle = model_manager.get_bundle("cora")
    split_data = torch.load(bundle.info["split_file"], map_location="cpu", weights_only=True)
    test_edge_label_index = split_data["test"]["edge_label_index"].to(model_manager.device)
    y_true = split_data["test"]["edge_label"].numpy().astype(int)

    test_struct = compute_local_structural_features(
        split_data["test"]["edge_index"],
        split_data["test"]["edge_label_index"],
        bundle.num_nodes,
    ).to(model_manager.device)

    with torch.no_grad():
        base_probs = torch.sigmoid(bundle.baseline_model.decode(bundle.z_baseline, test_edge_label_index)).cpu().numpy()
        imp_probs = torch.sigmoid(
            bundle.improved_model.decode(bundle.z_improved, test_edge_label_index, local_struct_feats=test_struct)
        ).cpu().numpy()

    base_auc = roc_auc_score(y_true, base_probs)
    imp_auc = roc_auc_score(y_true, imp_probs)
    assert abs(base_auc - 0.8773) < 1e-4, f"Lệch GCN Baseline AUC: {base_auc}"
    assert abs(imp_auc - 0.9150) < 1e-4, f"Lệch Improved GCN AUC: {imp_auc}"
    print(f"[PASS] Nhất quán 100% thực nghiệm Cora | GCN Baseline AUC={base_auc:.4f} | Improved GCN AUC={imp_auc:.4f}")


def test_node_prediction_for_dataset(dataset: str):
    bundle = model_manager.get_bundle(dataset)
    preset_id = bundle.demo_presets[0]["node_id"] if bundle.demo_presets else 0

    res = client.get("/api/predict/node", params={"dataset": dataset, "node_id": preset_id, "top_k": 10})
    assert res.status_code == 200, res.text
    body = res.json()

    recs_imp = body["recommendations_improved"]
    recs_base = body["recommendations_baseline"]
    assert len(recs_imp) == 10
    assert len(recs_base) == 10

    existing = bundle.neighbors[preset_id]
    for label, recs in [("Improved", recs_imp), ("Baseline", recs_base)]:
        seen = set()
        for item in recs:
            tid = item["node_id"]
            assert tid != preset_id, f"{label}: đề xuất trùng chính nút đang chọn!"
            assert tid not in existing, f"{label}: đề xuất nhầm liên kết đã tồn tại!"
            assert tid not in seen, f"{label}: trùng lặp nút đề xuất!"
            seen.add(tid)
            assert math.isfinite(item["improved_prob"]) and 0.0 <= item["improved_prob"] <= 1.0
            assert math.isfinite(item["baseline_prob"]) and 0.0 <= item["baseline_prob"] <= 1.0

    # Đảm bảo thứ tự giảm dần theo điểm dự đoán
    imp_probs = [x["improved_prob"] for x in recs_imp]
    assert imp_probs == sorted(imp_probs, reverse=True)

    comp = body["comparison"]
    assert comp["both_count"] + comp["only_improved_count"] == 10
    assert comp["both_count"] + comp["only_baseline_count"] == 10
    assert len(body["subgraph"]["nodes"]) > 1
    assert len(body["subgraph"]["edges"]) >= 10
    lw = body["model_internals"]["layer_weights"]
    assert len(lw) == 3 and abs(sum(lw) - 1.0) < 1e-2

    print(
        f"[PASS] /api/predict/node ({dataset}, node=#{preset_id}, deg={body['selected_node']['degree']}) | "
        f"Suy luận: {body['inference_ms']} ms | Trúng tập Test ẩn (Imp/Base): "
        f"{comp['improved_hidden_hits']}/{comp['baseline_hidden_hits']}"
    )


def test_pair_prediction_and_error_handling():
    res = client.post("/api/predict/pair", json={"dataset": "cora", "u": 0, "v": 10})
    assert res.status_code == 200, res.text
    p = res.json()
    assert 0.0 <= p["baseline_prob"] <= 1.0
    assert 0.0 <= p["improved_prob"] <= 1.0
    assert isinstance(p["explanation_summary"], str) and len(p["explanation_summary"]) > 10

    # Kiểm tra các ca ngoại lệ (Mục 9 & 10)
    r_self = client.post("/api/predict/pair", json={"dataset": "cora", "u": 5, "v": 5})
    assert r_self.status_code == 400
    assert "self-loop" in r_self.json()["detail"].lower()

    r_oob = client.get("/api/predict/node", params={"dataset": "cora", "node_id": 999999})
    assert r_oob.status_code == 400

    r_bad_ds = client.get("/api/predict/node", params={"dataset": "unknown_net", "node_id": 0})
    assert r_bad_ds.status_code == 400

    print(
        f"[PASS] /api/predict/pair (u=0, v=10: Base={p['baseline_prob']}, Imp={p['improved_prob']}, "
        f"{p['inference_ms']} ms) & xử lý ngoại lệ 400 chuẩn"
    )


def test_reports_and_figures():
    res = client.get("/api/reports")
    assert res.status_code == 200, res.text
    rep = res.json()
    assert len(rep["tables"]["cora_comparison"]) == 7
    assert len(rep["tables"]["facebook_comparison"]) == 7
    assert len(rep["tables"]["ablation_cora"]) == 5
    assert len(rep["tables"]["multi_seed_cora"]) == 2
    assert len(rep["figures"]) == 11

    # Kiểm tra phục vụ file ảnh biểu đồ thật
    fig_res = client.get(rep["figures"][-1]["url"])
    assert fig_res.status_code == 200
    assert fig_res.headers["content-type"].startswith("image/")
    print("[PASS] /api/reports (đủ 7 dòng Cora, 7 dòng Facebook, 5 dòng Ablation & 11/11 biểu đồ phục vụ HTTP 200)")


def test_custom_upload_security_and_mode2():
    """Kiểm thử đầy đủ chức năng Upload Tab 2 theo checklist Mục 9 & Mục 10."""
    # 1. File sai định dạng
    r_ext = client.post("/api/custom/upload", files={"file": ("malware.exe", b"source,target\n1,2\n", "application/octet-stream")})
    assert r_ext.status_code == 400

    # 2. File rỗng
    r_empty = client.post("/api/custom/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert r_empty.status_code == 400

    # 3. File thiếu cột
    r_col = client.post("/api/custom/upload", files={"file": ("bad.csv", b"only_one_col\n1\n2\n3\n", "text/csv")})
    assert r_col.status_code == 400

    # 4. File có self-loop, cạnh trùng (xuôi & ngược), dòng thiếu và ID hợp lệ
    messy_csv = (
        "source,target\n"
        "A,B\n"
        "B,A\n"          # trùng ngược
        "A,A\n"          # self-loop
        "B,C\n"
        "C,D\n"
        "D,A\n"
        "A,\n"           # thiếu giá trị
        "E,F\n"
        "D,E\n"
    ).encode("utf-8")
    r_messy = client.post("/api/custom/upload", files={"file": ("messy.csv", messy_csv, "text/csv")})
    assert r_messy.status_code == 200, r_messy.text
    m_body = r_messy.json()
    assert m_body["cleaning_report"]["self_loops_removed"] == 1
    assert m_body["cleaning_report"]["duplicate_edges_removed"] == 1
    assert m_body["cleaning_report"]["missing_rows_removed"] == 1
    assert m_body["cleaning_report"]["final_unique_edges"] == 6

    # 5. Chạy thử mạng xã hội thật Zachary's Karate Club (1977) + Heuristic + Huấn luyện Chế độ 2 (Improved GCN)
    r_sample = client.post("/api/custom/sample")
    assert r_sample.status_code == 200, r_sample.text
    s_body = r_sample.json()
    gid = s_body["graph_id"]
    default_node = s_body["default_node"]
    assert s_body["stats"]["num_nodes"] == 34
    assert s_body["stats"]["num_edges"] == 78
    assert s_body["mode2_training"]["eligible"] is True

    r_pred_h = client.get("/api/custom/predict", params={"graph_id": gid, "node_name": default_node, "top_k": 5})
    assert r_pred_h.status_code == 200, r_pred_h.text
    ph = r_pred_h.json()
    assert ph["mode_used"] == "heuristic_aa"
    assert len(ph["recommendations"]) == 5
    assert all(rec["node_name"] != default_node for rec in ph["recommendations"])

    # Huấn luyện đối chứng Chế độ 2: GCN Baseline vs Improved GCN ngay trên mạng thật Karate Club (1977)
    r_train = client.post("/api/custom/train", params={"graph_id": gid})
    assert r_train.status_code == 200, r_train.text
    t_body = r_train.json()
    tm = t_body["metrics"]
    bm = t_body["baseline_metrics"]
    assert tm["data_leakage"] == 0
    assert 0.0 <= tm["test_auc"] <= 1.0
    assert 0.0 <= bm["test_auc"] <= 1.0

    r_pred_g = client.get("/api/custom/predict", params={"graph_id": gid, "node_name": default_node, "top_k": 5})
    assert r_pred_g.status_code == 200, r_pred_g.text
    pg = r_pred_g.json()
    assert pg["mode_used"] == "improved_gcn_custom"
    assert all(
        rec["improved_prob"] is not None and rec["baseline_prob"] is not None
        for rec in pg["recommendations"]
    )

    print(
        f"[PASS] Tab 2 Upload & Đối chứng Chế độ 2 trên Karate Club (1977) "
        f"(Base AUC={bm['test_auc']} vs Imp AUC={tm['test_auc']}, AP={tm['test_ap']}, thời gian={tm['train_seconds']}s)"
    )


def test_frontend_and_static_assets():
    r_home = client.get("/")
    assert r_home.status_code == 200
    html = r_home.text
    for elem_id in [
        "tab-explore",
        "tab-upload",
        "tab-reports",
        "tab-about",
        "btn-open-guide",
        "history-panel",
        "btn-export-explore-csv",
        "btn-export-custom-csv",
        "model-internals-strip",
        "error-analysis-box",
    ]:
        assert elem_id in html, f"Thiếu {elem_id} trong index.html"

    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/karate_club_1977.csv").status_code == 200
    print("[PASS] Giao diện 4 Tab (/), Hướng dẫn nhanh, Lịch sử CSDL, nút Xuất CSV & tệp tĩnh (HTTP 200)")


def test_low_memory_render_mode_and_storage():
    """Kiểm chứng chế độ LOW_MEMORY_MODE=1 (cho Render 512MB RAM) khớp 100% chế độ đầy đủ & DB history."""
    lite_manager = ModelManager(low_memory_mode=True, max_cached_datasets=1)
    lite_inf = InferenceService(lite_manager)

    full_inf = InferenceService(model_manager)
    for ds, nid in [("cora", 650), ("facebook", 3402)]:
        res_full = full_inf.predict_for_node(ds, nid, top_k=10)
        res_lite = lite_inf.predict_for_node(ds, nid, top_k=10)
        assert lite_manager.get_bundle(ds).loaded_mode == "low_memory_bundle"
        assert len(lite_manager._cache) <= 1  # LRU giải phóng RAM đúng giới hạn

        ids_full = [x["node_id"] for x in res_full["recommendations_improved"]]
        ids_lite = [x["node_id"] for x in res_lite["recommendations_improved"]]
        assert ids_full == ids_lite, f"Lệch Top-10 giữa full và lite trên {ds}"

        for a, b in zip(res_full["recommendations_improved"], res_lite["recommendations_improved"]):
            assert abs(a["improved_prob"] - b["improved_prob"]) < 1e-3
            assert abs(a["baseline_prob"] - b["baseline_prob"]) < 1e-3
            if a["feature_cosine"] is not None:
                assert abs(a["feature_cosine"] - b["feature_cosine"]) < 1e-3

    # Kiểm tra lớp lưu trữ lịch sử truy vấn (/api/history — SQLite local / sẵn sàng PostgreSQL Clever Cloud)
    r_hist = client.get("/api/history?limit=10")
    assert r_hist.status_code == 200, r_hist.text
    h_data = r_hist.json()
    assert len(h_data["items"]) >= 1

    # Kiểm tra lazy-import: khởi động web.app ở LOW_MEMORY_MODE=1 KHÔNG nạp torch_geometric vào RAM
    env = os.environ.copy()
    env["LOW_MEMORY_MODE"] = "1"
    env["MAX_CACHED_DATASETS"] = "1"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import web.app; assert 'torch_geometric' not in sys.modules, 'PyG bi nap som!'",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Lazy-import PyG thất bại: {probe.stderr}"

    print(
        f"[PASS] Chế độ Render LOW_MEMORY_MODE (LRU cache <= 1, lazy-import PyG=OK) khớp 100% Top-10 & Cosine trên cả Cora + Facebook | "
        f"Storage ({h_data['storage_backend']}): {len(h_data['items'])} bản ghi"
    )


def main():
    print("===== KIỂM THỬ TOÀN DIỆN ĐỢT 4 — FULL WEBSITE, AI, RENDER LITE & STORAGE =====")
    test_frontend_and_static_assets()
    test_health_and_datasets()
    test_consistency_with_research_results()
    test_node_prediction_for_dataset("cora")
    test_node_prediction_for_dataset("facebook")
    test_pair_prediction_and_error_handling()
    test_reports_and_figures()
    test_custom_upload_security_and_mode2()
    test_low_memory_render_mode_and_storage()
    print("\nTẤT CẢ 9 NHÓM KIỂM THỬ ĐỀU ĐẠT 100%!")


if __name__ == "__main__":
    main()

