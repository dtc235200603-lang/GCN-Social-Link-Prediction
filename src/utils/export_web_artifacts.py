"""
Xuất gói dữ liệu suy luận siêu nhẹ (web_bundle_cora.pt, web_bundle_facebook.pt)
từ 100% checkpoint thật và bộ chia khóa cứng để chạy tiết kiệm RAM trên Render (512 MB).
Giữ nguyên 100% độ chính xác toán học (kiểm chứng sai số AUC = 0.0000 ngay sau khi xuất).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.gcn_baseline import GCNLinkPrediction
from src.models.improved_gcn import ImprovedGCNLinkPrediction
from src.utils.graph_features import compute_local_structural_features

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def export_one_dataset(
    key: str,
    split_file: Path,
    baseline_ckpt: Path,
    improved_ckpt: Path,
    expected_base_auc: float,
    expected_imp_auc: float,
) -> Path:
    print(f"\n===== ĐÓNG GÓI BẢN NHẸ CHO RENDER: {key.upper()} =====")
    split_data = torch.load(split_file, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])
    x_cpu = split_data["x"].float()
    num_features = int(x_cpu.size(1))
    obs_edge_index = split_data["test"]["edge_index"]
    test_edge_label_index = split_data["test"]["edge_label_index"]
    test_edge_label = split_data["test"]["edge_label"]
    y_true = test_edge_label.numpy().astype(int)

    # 1. Nạp 2 checkpoint thật và tính chính xác node embeddings z
    base_model = GCNLinkPrediction(num_features, 64, 64, dropout=0.3)
    base_model.load_state_dict(torch.load(baseline_ckpt, map_location="cpu", weights_only=True))
    base_model.eval()

    imp_model = ImprovedGCNLinkPrediction(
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
    )
    imp_model.load_state_dict(torch.load(improved_ckpt, map_location="cpu", weights_only=True))
    imp_model.eval()

    with torch.no_grad():
        z_baseline = base_model.encode(x_cpu, obs_edge_index).cpu().clone()
        z_improved = imp_model.encode(x_cpu, obs_edge_index).cpu().clone()

    # 2. Chỉ trích xuất trọng số lớp decoder_mlp (~34 KB!) và trọng số đa tầng (0/1/2-hop)
    decoder_state = {k: v.detach().cpu().clone() for k, v in imp_model.decoder_mlp.state_dict().items()}
    lw_tensor = imp_model.encoder.get_layer_weights()
    layer_weights = lw_tensor.detach().cpu().float().clone() if lw_tensor is not None else torch.tensor([1/3, 1/3, 1/3])

    # 3. Chuẩn hóa ma trận X thưa sang CSR gọn nhẹ (chỉ lưu phần tử khác 0) để tính Cosine Similarity chính xác 100%
    x_np = x_cpu.numpy()
    norms = np.linalg.norm(x_np, axis=1)
    has_features = norms > 1e-12
    x_unit = np.zeros_like(x_np, dtype=np.float32)
    x_unit[has_features] = x_np[has_features] / norms[has_features, None]

    nz_rows, nz_cols = np.nonzero(x_unit)
    nz_vals = x_unit[nz_rows, nz_cols].astype(np.float32)
    indptr = np.zeros(num_nodes + 1, dtype=np.int32)
    np.add.at(indptr[1:], nz_rows, 1)
    np.cumsum(indptr, out=indptr)

    # 4. Chỉ lưu cạnh dương tập Test (để gắn nhãn đối chiếu sau suy luận)
    pos_mask = test_edge_label == 1
    test_pos_edge_index = test_edge_label_index[:, pos_mask].cpu().clone()

    payload = {
        "key": key,
        "num_nodes": num_nodes,
        "num_features": num_features,
        "z_baseline": z_baseline,
        "z_improved": z_improved,
        "improved_decoder_state": decoder_state,
        "improved_layer_weights": layer_weights,
        "obs_edge_index": obs_edge_index.cpu().clone(),
        "test_pos_edge_index": test_pos_edge_index,
        "x_csr_indptr": torch.from_numpy(indptr),
        "x_csr_indices": torch.from_numpy(nz_cols.astype(np.int32)),
        "x_csr_values": torch.from_numpy(nz_vals),
        "has_features": torch.from_numpy(has_features),
        "baseline_params": int(sum(p.numel() for p in base_model.parameters())),
        "improved_params": int(sum(p.numel() for p in imp_model.parameters())),
    }
    if "y" in split_data and split_data["y"] is not None:
        payload["y"] = split_data["y"].cpu().clone()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / f"web_bundle_{key}.pt"
    torch.save(payload, out_path)

    # 5. Đọc lại bằng weights_only=True và kiểm chứng độ chính xác AUC = 0.0000 sai số!
    reloaded = torch.load(out_path, map_location="cpu", weights_only=True)
    dec = torch.nn.Sequential(
        torch.nn.Linear(64 * 2 + 2, 64),
        torch.nn.LayerNorm(64),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(64, 1),
    )
    dec.load_state_dict(reloaded["improved_decoder_state"])
    dec.eval()

    src, dst = test_edge_label_index[0], test_edge_label_index[1]
    test_struct = compute_local_structural_features(obs_edge_index, test_edge_label_index, num_nodes)
    with torch.no_grad():
        zb = reloaded["z_baseline"]
        zi = reloaded["z_improved"]
        base_probs = torch.sigmoid((zb[src] * zb[dst]).sum(dim=1)).numpy()
        pair_feat = torch.cat([zi[src] * zi[dst], torch.abs(zi[src] - zi[dst]), test_struct], dim=-1)
        imp_probs = torch.sigmoid(dec(pair_feat).squeeze(-1)).numpy()

    base_auc = roc_auc_score(y_true, base_probs)
    imp_auc = roc_auc_score(y_true, imp_probs)
    assert abs(base_auc - expected_base_auc) < 1e-4, f"Sai lệch Base AUC: {base_auc} vs {expected_base_auc}"
    assert abs(imp_auc - expected_imp_auc) < 1e-4, f"Sai lệch Imp AUC: {imp_auc} vs {expected_imp_auc}"

    orig_mb = (split_file.stat().st_size + baseline_ckpt.stat().st_size + improved_ckpt.stat().st_size) / (1024 * 1024)
    new_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"File gốc (split + 2 ckpt): {orig_mb:.2f} MB  -->  Gói web nhẹ: {new_mb:.2f} MB (giảm {(1 - new_mb/orig_mb)*100:.1f}%)")
    print(f"[PASS] Kiểm chứng khớp 100% | Base AUC={base_auc:.4f} (chuẩn {expected_base_auc}) | Imp AUC={imp_auc:.4f} (chuẩn {expected_imp_auc})")
    return out_path


def main():
    export_one_dataset(
        key="cora",
        split_file=SPLITS_DIR / "cora_split_seed42.pt",
        baseline_ckpt=MODELS_DIR / "best_gcn_baseline.pt",
        improved_ckpt=MODELS_DIR / "best_improved_gcn.pt",
        expected_base_auc=0.8773,
        expected_imp_auc=0.9150,
    )
    export_one_dataset(
        key="facebook",
        split_file=SPLITS_DIR / "facebook_split_seed42.pt",
        baseline_ckpt=MODELS_DIR / "best_gcn_baseline_facebook.pt",
        improved_ckpt=MODELS_DIR / "best_improved_gcn_facebook.pt",
        expected_base_auc=0.9897,
        expected_imp_auc=0.9955,
    )
    print("\nHoàn tất đóng gói bản nhẹ cho Render!")


if __name__ == "__main__":
    main()

