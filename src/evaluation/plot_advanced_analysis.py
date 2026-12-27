"""
Xuất 2 biểu đồ học thuật chuyên sâu (300 DPI) từ 100% dữ liệu & checkpoint thật:
  - 10_degree_distribution_cora_vs_facebook.png (phân bố bậc nút log-log power-law cho Chương 2)
  - 11_improved_gcn_internals_and_tsne.png (t-SNE 7 chủ đề Cora + phân bố trọng số cạnh thích nghi)
"""

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.gcn_baseline import GCNLinkPrediction
from src.models.improved_gcn import ImprovedGCNLinkPrediction

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

CORA_TOPICS = [
    "Theory",
    "Reinforcement",
    "Genetic Alg.",
    "Neural Nets",
    "Probabilistic",
    "Case Based",
    "Rule Learning",
]


def reconstruct_full_undirected_degrees(split_data: dict) -> tuple[np.ndarray, int]:
    """Khôi phục đúng 100% tập cạnh vô hướng gốc (80% quan sát + 20% test dương) để tính bậc nút thật."""
    num_nodes = int(split_data["num_nodes"])
    obs_ei = split_data["test"]["edge_index"]
    pos_mask = split_data["test"]["edge_label"] == 1
    pos_ei = split_data["test"]["edge_label_index"][:, pos_mask]

    edge_set = set()
    for ei in [obs_ei, pos_ei]:
        for u, v in zip(ei[0].tolist(), ei[1].tolist()):
            if u != v:
                edge_set.add((min(u, v), max(u, v)))

    deg = np.zeros(num_nodes, dtype=np.int32)
    for u, v in edge_set:
        deg[u] += 1
        deg[v] += 1
    return deg, len(edge_set)


def plot_degree_distribution(cora_split: dict, fb_split: dict, out_path: Path) -> None:
    cora_deg, cora_edges = reconstruct_full_undirected_degrees(cora_split)
    fb_deg, fb_edges = reconstruct_full_undirected_degrees(fb_split)

    assert cora_edges == 5278, f"Số cạnh Cora không khớp: {cora_edges}"
    assert fb_edges == 88234, f"Số cạnh Facebook không khớp: {fb_edges}"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    configs = [
        (
            axes[0],
            cora_deg,
            "Cora — Mạng trích dẫn học thuật (thưa)",
            "#2563eb",
            f"N = {len(cora_deg):,} | E = {cora_edges:,}\nAvg deg = {cora_deg.mean():.2f} | Max = {cora_deg.max()}",
        ),
        (
            axes[1],
            fb_deg,
            "SNAP ego-Facebook — Mạng xã hội thực tế (dày)",
            "#dc2626",
            f"N = {len(fb_deg):,} | E = {fb_edges:,}\nAvg deg = {fb_deg.mean():.2f} | Max = {fb_deg.max():,}",
        ),
    ]

    for ax, deg, title, color, box_text in configs:
        counts = Counter(deg[deg > 0].tolist())
        ks = np.array(sorted(counts.keys()), dtype=np.float64)
        vs = np.array([counts[int(k)] for k in ks], dtype=np.float64)

        ax.scatter(ks, vs, s=26, alpha=0.78, color=color, edgecolors="white", linewidth=0.4, label="Số nút theo bậc k")

        # Đường hồi quy log-log minh họa xu hướng phân bố đuôi dài (power-law)
        log_k = np.log10(ks)
        log_v = np.log10(vs)
        slope, intercept = np.polyfit(log_k, log_v, 1)
        fit_v = 10 ** (intercept + slope * log_k)
        ax.plot(ks, fit_v, linestyle="--", linewidth=1.8, color="#0f172a", alpha=0.85, label=f"Xu hướng log-log (γ ≈ {-slope:.2f})")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=10)
        ax.set_xlabel("Bậc nút k (thang log)", fontsize=10.5)
        ax.set_ylabel("Số lượng nút có bậc k (thang log)", fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.28)
        ax.legend(loc="upper right", frameon=True, fontsize=9.0)
        ax.text(
            0.04, 0.06, box_text,
            transform=ax.transAxes,
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
        )

    fig.suptitle(
        "Phân bố bậc nút trên thang Log-Log: Quy luật lũy thừa (Power-Law) của Cora và SNAP ego-Facebook",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã xuất: {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


def plot_tsne_and_internals(cora_split: dict, out_path: Path) -> None:
    x = cora_split["x"].float()
    edge_index = cora_split["test"]["edge_index"]
    y = cora_split["y"].numpy().astype(int)

    # Nạp 2 checkpoint thật trên Cora
    base_model = GCNLinkPrediction(in_channels=x.size(1), hidden_channels=64, out_channels=64, dropout=0.3)
    base_model.load_state_dict(torch.load(MODELS_DIR / "best_gcn_baseline.pt", map_location="cpu", weights_only=True))
    base_model.eval()

    imp_model = ImprovedGCNLinkPrediction(
        in_channels=x.size(1),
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
    imp_model.load_state_dict(torch.load(MODELS_DIR / "best_improved_gcn.pt", map_location="cpu", weights_only=True))
    imp_model.eval()

    with torch.no_grad():
        z_base = base_model.encode(x, edge_index).numpy()
        z_imp, (w1, w2) = imp_model.encoder(x, edge_index, return_edge_weights=True)
        z_imp_np = z_imp.numpy()
        w1_np = w1.numpy()
        w2_np = w2.numpy()
        alpha = imp_model.encoder.get_layer_weights().numpy()

    sil_base = float(silhouette_score(z_base, y, metric="cosine"))
    sil_imp = float(silhouette_score(z_imp_np, y, metric="cosine"))
    print(f"Cosine Silhouette (7 chủ đề Cora) | GCN Baseline: {sil_base:.4f} | Improved GCN: {sil_imp:.4f}")

    tsne = TSNE(n_components=2, perplexity=30, max_iter=750, init="pca", random_state=42)
    emb_base_2d = tsne.fit_transform(z_base)

    tsne2 = TSNE(n_components=2, perplexity=30, max_iter=750, init="pca", random_state=42)
    emb_imp_2d = tsne2.fit_transform(z_imp_np)

    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    # Panel 1 & 2: t-SNE 7 chủ đề Cora
    for ax, emb_2d, title, sil in [
        (axes[0], emb_base_2d, "t-SNE Embedding — GCN Baseline", sil_base),
        (axes[1], emb_imp_2d, "t-SNE Embedding — Improved GCN (Đề xuất)", sil_imp),
    ]:
        for cls_id in range(7):
            mask = y == cls_id
            ax.scatter(
                emb_2d[mask, 0],
                emb_2d[mask, 1],
                s=10,
                alpha=0.72,
                color=cmap(cls_id),
                label=CORA_TOPICS[cls_id],
            )
        ax.set_title(f"{title}\n(Cosine Silhouette = {sil:.4f})", fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE Dim 1", fontsize=9.5)
        ax.set_ylabel("t-SNE Dim 2", fontsize=9.5)

    axes[1].legend(
        loc="upper right",
        fontsize=7.6,
        frameon=True,
        markerscale=1.5,
        framealpha=0.9,
    )

    # Panel 3: Phân bố trọng số cạnh thích nghi tầng 1 vs tầng 2 + Trọng số đa tầng
    ax3 = axes[2]
    ax3.hist(w1_np, bins=28, alpha=0.72, color="#2563eb", density=True, label=f"Tầng 1 (TB = {w1_np.mean():.3f})")
    ax3.hist(w2_np, bins=28, alpha=0.72, color="#dc2626", density=True, label=f"Tầng 2 (TB = {w2_np.mean():.3f})")
    ax3.axvline(1.0, color="#0f172a", linestyle="--", linewidth=1.6, label="GCN gốc (w = 1.000)")
    ax3.set_title("Cơ chế thích nghi nội tại của Improved GCN\n(Trọng số cạnh & Tổng hợp đa tầng)", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlabel("Trọng số cạnh thích nghi w(u, v) ∈ (0.5, 1.5)", fontsize=9.8)
    ax3.set_ylabel("Mật độ phân bố", fontsize=9.8)
    ax3.grid(axis="y", linestyle="--", alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8.4, frameon=True)

    layer_box = (
        "Trọng số tổng hợp đa tầng học được:\n"
        f"• 0-hop (gốc): {alpha[0] * 100:.1f}%\n"
        f"• 1-hop (tầng 1): {alpha[1] * 100:.1f}%\n"
        f"• 2-hop (tầng 2): {alpha[2] * 100:.1f}%"
    )
    ax3.text(
        0.04, 0.48, layer_box,
        transform=ax3.transAxes,
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.95),
    )

    fig.suptitle(
        "Trực quan hóa không gian nhúng (t-SNE) và cơ chế chống Over-smoothing của Improved GCN trên Cora",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã xuất: {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cora_split = torch.load(SPLITS_DIR / "cora_split_seed42.pt", map_location="cpu", weights_only=True)
    fb_split = torch.load(SPLITS_DIR / "facebook_split_seed42.pt", map_location="cpu", weights_only=True)

    print("===== ĐỢT 2: XUẤT 2 BIỂU ĐỒ HỌC THUẬT CHUYÊN SÂU (300 DPI) =====")
    plot_degree_distribution(cora_split, fb_split, FIGURES_DIR / "10_degree_distribution_cora_vs_facebook.png")
    plot_tsne_and_internals(cora_split, FIGURES_DIR / "11_improved_gcn_internals_and_tsne.png")
    print("Hoàn tất xuất biểu đồ 10 và 11!")


if __name__ == "__main__":
    main()

