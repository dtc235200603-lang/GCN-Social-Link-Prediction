"""
Script chạy trên Google Colab (khuyến nghị bật GPU T4) để huấn luyện 4 mô hình GNN
(GCN Baseline, GraphSAGE, GAT, Improved GCN) trên bộ dữ liệu khóa cứng facebook_split_seed42.pt.
Kiến trúc 4 mô hình khớp 100% với src/models/ trên Windows để nạp lại checkpoint trực tiếp.
"""

import csv
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from torch_geometric.nn import GCNConv, SAGEConv, GATConv


# ==============================================================================
# 1. CÁC HÀM TIỆN ÍCH (SEED, ĐẶC TRƯNG CỤC BỘ, CHỐNG DATA LEAKAGE, P@K/R@K)
# ==============================================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_adjacency_sets(edge_index: torch.Tensor, num_nodes: int) -> list[set[int]]:
    neighbors = [set() for _ in range(num_nodes)]
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if u != v:
            neighbors[u].add(v)
            neighbors[v].add(u)
    return neighbors


def check_no_leakage(
    neighbors: list[set[int]],
    edge_label_index: torch.Tensor,
    edge_label: torch.Tensor,
) -> int:
    pos_mask = edge_label == 1
    pos_src = edge_label_index[0][pos_mask].tolist()
    pos_dst = edge_label_index[1][pos_mask].tolist()
    return sum(1 for u, v in zip(pos_src, pos_dst) if v in neighbors[u])


def compute_local_structural_features(
    edge_index: torch.Tensor,
    edge_label_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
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


def compute_precision_recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, float]:
    total_pos = int(y_true.sum())
    sorted_scores = np.sort(scores)[::-1]
    threshold = sorted_scores[k - 1]
    above_mask = scores > threshold
    equal_mask = scores == threshold
    n_above = int(above_mask.sum())
    pos_above = float(y_true[above_mask].sum())
    n_equal = int(equal_mask.sum())
    pos_equal = float(y_true[equal_mask].sum())
    tp_at_k = pos_above + (k - n_above) * (pos_equal / n_equal if n_equal > 0 else 0.0)
    return tp_at_k / k, tp_at_k / total_pos


# ==============================================================================
# 2. KIẾN TRÚC 4 MÔ HÌNH GNN (KHỚP 100% VỚI src/models/ TRÊN WINDOWS)
# ==============================================================================
class GCNEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GCNLinkPrediction(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = GCNEncoder(in_channels, hidden_channels, out_channels, dropout)

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=1)

    def forward(self, x, edge_index, edge_label_index, local_struct_feats=None):
        return self.decode(self.encode(x, edge_index), edge_label_index)


class GraphSAGEEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        normalize: bool = True,
    ):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean", normalize=normalize)
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr="mean", normalize=normalize)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGELinkPrediction(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        normalize: bool = True,
    ):
        super().__init__()
        self.encoder = GraphSAGEEncoder(in_channels, hidden_channels, out_channels, dropout, normalize)

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=1)

    def forward(self, x, edge_index, edge_label_index, local_struct_feats=None):
        return self.decode(self.encode(x, edge_index), edge_label_index)


class GATEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        heads: int = 4,
        out_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GATLinkPrediction(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        heads: int = 4,
        out_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = GATEncoder(in_channels, hidden_channels, heads, out_channels, dropout)

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=1)

    def forward(self, x, edge_index, edge_label_index, local_struct_feats=None):
        return self.decode(self.encode(x, edge_index), edge_label_index)


class AdaptiveEdgeWeight(nn.Module):
    def __init__(self, hidden_channels: int, edge_hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_channels * 2, edge_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(edge_hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        edge_feat = torch.cat([h[src] * h[dst], torch.abs(h[src] - h[dst])], dim=-1)
        return 0.5 + torch.sigmoid(self.net(edge_feat).squeeze(-1))


class ImprovedGCNEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        use_adaptive_weight: bool = True,
        use_multilayer: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_adaptive_weight = use_adaptive_weight
        self.use_multilayer = use_multilayer

        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.norm0 = nn.LayerNorm(hidden_channels)
        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels)

        if self.use_adaptive_weight:
            self.edge_weight1 = AdaptiveEdgeWeight(hidden_channels, edge_hidden=32, dropout=dropout)
            self.edge_weight2 = AdaptiveEdgeWeight(hidden_channels, edge_hidden=32, dropout=dropout)

        if self.use_multilayer:
            self.layer_logits = nn.Parameter(torch.zeros(3))

    def get_layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0) if self.use_multilayer else None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        h0 = self.norm0(F.relu(self.input_proj(F.dropout(x, p=self.dropout, training=self.training))))
        w1 = self.edge_weight1(h0, edge_index) if self.use_adaptive_weight else None
        h1 = self.norm1(F.relu(self.conv1(h0, edge_index, edge_weight=w1)))
        h1_drop = F.dropout(h1, p=self.dropout, training=self.training)
        w2 = self.edge_weight2(h1_drop, edge_index) if self.use_adaptive_weight else None
        h2 = self.norm2(self.conv2(h1_drop, edge_index, edge_weight=w2))

        if self.use_multilayer:
            alpha = torch.softmax(self.layer_logits, dim=0)
            return alpha[0] * h0 + alpha[1] * h1 + alpha[2] * h2
        return h2


class ImprovedGCNLinkPrediction(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        dropout: float = 0.3,
        struct_dim: int = 2,
        struct_dropout: float = 0.2,
        use_adaptive_weight: bool = True,
        use_multilayer: bool = True,
        use_mlp_decoder: bool = True,
        use_local_struct: bool = True,
    ):
        super().__init__()
        self.use_mlp_decoder = use_mlp_decoder
        self.use_local_struct = use_local_struct
        self.struct_dropout = struct_dropout
        self.encoder = ImprovedGCNEncoder(
            in_channels, hidden_channels, out_channels, dropout, use_adaptive_weight, use_multilayer
        )
        decoder_in_dim = out_channels * 2 + (struct_dim if use_local_struct else 0)
        self.decoder_mlp = nn.Sequential(
            nn.Linear(decoder_in_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, x, edge_index):
        return self.encoder(x, edge_index)

    def decode(self, z, edge_label_index, local_struct_feats=None):
        src, dst = edge_label_index[0], edge_label_index[1]
        pair_feat = torch.cat([z[src] * z[dst], torch.abs(z[src] - z[dst])], dim=-1)
        if self.use_local_struct:
            s_feat = F.dropout(local_struct_feats, p=self.struct_dropout, training=self.training)
            pair_feat = torch.cat([pair_feat, s_feat], dim=-1)
        return self.decoder_mlp(pair_feat).squeeze(-1)

    def forward(self, x, edge_index, edge_label_index, local_struct_feats=None):
        z = self.encode(x, edge_index)
        return self.decode(z, edge_label_index, local_struct_feats=local_struct_feats)


# ==============================================================================
# 3. HUẤN LUYỆN & ĐÁNH GIÁ CẢ 4 MÔ HÌNH TRÊN SNAP FACEBOOK
# ==============================================================================
@torch.no_grad()
def evaluate_model(model, x, edge_index, edge_label_index, edge_label, local_struct_feats=None):
    model.eval()
    logits = model(x, edge_index, edge_label_index, local_struct_feats=local_struct_feats)
    probs = torch.sigmoid(logits).cpu().numpy()
    y_true = edge_label.cpu().numpy().astype(int)
    y_pred = (probs >= 0.5).astype(int)
    p100, r100 = compute_precision_recall_at_k(y_true, probs, 100)
    p500, r500 = compute_precision_recall_at_k(y_true, probs, 500)
    return {
        "probs": probs,
        "auc": roc_auc_score(y_true, probs),
        "ap": average_precision_score(y_true, probs),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "p100": p100,
        "p500": p500,
        "r100": r100,
        "r500": r500,
        "cm": confusion_matrix(y_true, y_pred),
    }


def main():
    split_path = Path("/content/facebook_split_seed42.pt")
    if not split_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {split_path}! Hãy upload file facebook_split_seed42.pt lên thư mục /content/ của Colab trước."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | Device: {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    out_root = Path("/content/fb_bundle")
    models_out = out_root / "models"
    tables_out = out_root / "results" / "tables"
    logs_out = out_root / "results" / "logs"
    for d in [models_out, tables_out, logs_out]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Nạp dữ liệu & kiểm tra Data Leakage
    split_data = torch.load(split_path, map_location="cpu", weights_only=True)
    num_nodes = int(split_data["num_nodes"])

    val_leak = check_no_leakage(
        build_adjacency_sets(split_data["val"]["edge_index"], num_nodes),
        split_data["val"]["edge_label_index"],
        split_data["val"]["edge_label"],
    )
    test_leak = check_no_leakage(
        build_adjacency_sets(split_data["test"]["edge_index"], num_nodes),
        split_data["test"]["edge_label_index"],
        split_data["test"]["edge_label"],
    )
    print(f"Kiểm tra Data Leakage | Val: {val_leak} | Test: {test_leak}")
    if val_leak > 0 or test_leak > 0:
        raise RuntimeError(f"PHÁT HIỆN DATA LEAKAGE! val={val_leak}, test={test_leak}")

    # 2. Tính đặc trưng cục bộ [log1p(CN), log1p(AA)] một lần duy nhất
    print("Đang tính đặc trưng cấu trúc cục bộ [log1p(CN), log1p(AA)] cho Train/Val/Test...")
    t0 = time.perf_counter()
    train_struct = compute_local_structural_features(
        split_data["train"]["edge_index"], split_data["train"]["edge_label_index"], num_nodes
    ).to(device)
    val_struct = compute_local_structural_features(
        split_data["val"]["edge_index"], split_data["val"]["edge_label_index"], num_nodes
    ).to(device)
    test_struct = compute_local_structural_features(
        split_data["test"]["edge_index"], split_data["test"]["edge_label_index"], num_nodes
    ).to(device)
    print(f"Xong đặc trưng cục bộ trong {time.perf_counter() - t0:.2f}s")

    x = split_data["x"].to(device)
    train_edge_index = split_data["train"]["edge_index"].to(device)
    train_edge_label_index = split_data["train"]["edge_label_index"].to(device)
    train_edge_label = split_data["train"]["edge_label"].float().to(device)

    val_edge_index = split_data["val"]["edge_index"].to(device)
    val_edge_label_index = split_data["val"]["edge_label_index"].to(device)
    val_edge_label = split_data["val"]["edge_label"]

    test_edge_index = split_data["test"]["edge_index"].to(device)
    test_edge_label_index = split_data["test"]["edge_label_index"].to(device)
    test_edge_label = split_data["test"]["edge_label"]

    in_dim = x.size(1)

    model_configs = [
        (
            "GCN Baseline",
            "best_gcn_baseline_facebook.pt",
            lambda: GCNLinkPrediction(in_dim, 64, 64, dropout=0.3),
            0.01,
            0.0,
            False,
        ),
        (
            "GraphSAGE",
            "best_graphsage_baseline_facebook.pt",
            lambda: GraphSAGELinkPrediction(in_dim, 64, 64, dropout=0.3, normalize=True),
            0.01,
            5e-4,
            False,
        ),
        (
            "GAT",
            "best_gat_baseline_facebook.pt",
            lambda: GATLinkPrediction(in_dim, 16, heads=4, out_channels=64, dropout=0.3),
            0.005,
            5e-4,
            False,
        ),
        (
            "Improved GCN",
            "best_improved_gcn_facebook.pt",
            lambda: ImprovedGCNLinkPrediction(
                in_dim, 64, 64, dropout=0.3, struct_dim=2, struct_dropout=0.2,
                use_adaptive_weight=True, use_multilayer=True,
                use_mlp_decoder=True, use_local_struct=True,
            ),
            0.005,
            5e-4,
            True,
        ),
    ]

    max_epochs = 200
    patience = 20
    csv_rows = []
    npz_payload = {"y_true": test_edge_label.cpu().numpy().astype(int)}

    print("\n===== BẮT ĐẦU HUẤN LUYỆN 4 MÔ HÌNH GNN TRÊN SNAP FACEBOOK =====")
    for name, ckpt_name, builder, lr, wd, needs_struct in model_configs:
        set_seed(42)
        model = builder().to(device)
        params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        criterion = nn.BCEWithLogitsLoss()

        best_val_auc = -1.0
        best_val_ap = -1.0
        best_epoch = 0
        stop_epoch = max_epochs
        patience_counter = 0
        best_state_cpu = None

        t_start = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad()
            logits = model(
                x, train_edge_index, train_edge_label_index,
                local_struct_feats=train_struct if needs_struct else None,
            )
            loss = criterion(logits, train_edge_label)
            loss.backward()
            optimizer.step()

            val_m = evaluate_model(
                model, x, val_edge_index, val_edge_label_index, val_edge_label,
                local_struct_feats=val_struct if needs_struct else None,
            )
            if val_m["auc"] > best_val_auc:
                best_val_auc = val_m["auc"]
                best_val_ap = val_m["ap"]
                best_epoch = epoch
                patience_counter = 0
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= patience:
                stop_epoch = epoch
                break

        train_sec = time.perf_counter() - t_start
        ckpt_file = models_out / ckpt_name
        torch.save(best_state_cpu, ckpt_file)

        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
        test_m = evaluate_model(
            model, x, test_edge_index, test_edge_label_index, test_edge_label,
            local_struct_feats=test_struct if needs_struct else None,
        )

        print(
            f"\n[{name}] Params: {params} | BestEp: {best_epoch}/{stop_epoch} ({train_sec:.1f}s)\n"
            f"  Val  AUC: {best_val_auc:.4f} | Val  AP: {best_val_ap:.4f}\n"
            f"  Test AUC: {test_m['auc']:.4f} | Test AP: {test_m['ap']:.4f} | "
            f"Acc: {test_m['accuracy']:.4f} | Prec: {test_m['precision']:.4f} | "
            f"Rec: {test_m['recall']:.4f} | F1: {test_m['f1']:.4f}\n"
            f"  P@100: {test_m['p100']:.4f} | P@500: {test_m['p500']:.4f} | R@500: {test_m['r500']:.4f}\n"
            f"  Confusion Matrix: {test_m['cm'].tolist()}"
        )

        safe_key = name.lower().replace(" ", "_")
        npz_payload[f"scores_{safe_key}"] = test_m["probs"]

        csv_rows.append([
            name, "SNAP Facebook", "test (seed=42)", params, best_epoch, stop_epoch,
            f"{best_val_auc:.4f}", f"{best_val_ap:.4f}",
            f"{test_m['auc']:.4f}", f"{test_m['ap']:.4f}",
            f"{test_m['accuracy']:.4f}", f"{test_m['precision']:.4f}",
            f"{test_m['recall']:.4f}", f"{test_m['f1']:.4f}",
            f"{test_m['p100']:.4f}", f"{test_m['p500']:.4f}",
            f"{test_m['r100']:.4f}", f"{test_m['r500']:.4f}",
            f"{train_sec:.2f}",
        ])

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Lưu CSV + NPZ và nén gọn vào 1 file zip duy nhất để tải về
    csv_path = tables_out / "gnn_facebook_results.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "dataset", "split", "params", "best_epoch", "stop_epoch",
            "val_auc", "val_ap", "test_auc", "test_ap",
            "test_accuracy", "test_precision", "test_recall", "test_f1",
            "p_at_100", "p_at_500", "r_at_100", "r_at_500", "train_seconds",
        ])
        writer.writerows(csv_rows)

    npz_path = logs_out / "facebook_gnn_test_predictions.npz"
    np.savez(npz_path, **npz_payload)

    zip_path = Path("/content/facebook_results_bundle.zip")
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in out_root.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(out_root))

    print("\n============================================================")
    print(f"HOÀN TẤT! Đã đóng gói toàn bộ kết quả vào: {zip_path}")
    print(f"Dung lượng file zip: {zip_path.stat().st_size / (1024*1024):.2f} MB")
    print("Hãy tải file /content/facebook_results_bundle.zip về máy Windows!")
    print("============================================================")


if __name__ == "__main__":
    main()

