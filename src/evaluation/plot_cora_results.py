import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRED_NPZ = PROJECT_ROOT / "results" / "logs" / "cora_test_predictions.npz"
FULL_CSV = PROJECT_ROOT / "results" / "tables" / "full_comparison_cora.csv"
ABLATION_CSV = PROJECT_ROOT / "results" / "tables" / "ablation_study_cora.csv"
DEGREE_CSV = PROJECT_ROOT / "results" / "tables" / "degree_group_analysis_cora.csv"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

METHOD_STYLES = [
    ("Jaccard", "scores_jaccard", "#94a3b8", "--", 1.5),
    ("Common Neighbors", "scores_common_neighbors", "#64748b", "-.", 1.5),
    ("Adamic-Adar", "scores_adamic_adar", "#475569", ":", 1.8),
    ("GraphSAGE", "scores_graphsage", "#0ea5e9", "-", 1.9),
    ("GCN Baseline", "scores_gcn_baseline", "#2563eb", "-", 2.1),
    ("GAT", "scores_gat", "#f59e0b", "-", 2.1),
    ("Improved GCN (Đề xuất)", "scores_improved_gcn", "#dc2626", "-", 2.8),
]


def plot_roc_curves(data: np.lib.npyio.NpzFile, out_path: Path) -> None:
    y_true = data["y_true"]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    for label, key, color, ls, lw in METHOD_STYLES:
        scores = data[key]
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (AUC = 0.5000)")
    ax.set_title("So sánh đường cong ROC trên tập Test Cora", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (Tỷ lệ dương tính giả)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Tỷ lệ dương tính thật)", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(data: np.lib.npyio.NpzFile, out_path: Path) -> None:
    y_true = data["y_true"]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    for label, key, color, ls, lw in METHOD_STYLES:
        scores = data[key]
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, label=f"{label} (AP = {ap:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.axhline(y=0.5, color="#cbd5e1", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (AP = 0.5000)")
    ax.set_title("So sánh đường cong Precision-Recall trên tập Test Cora", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Độ phủ)", fontsize=11)
    ax.set_ylabel("Precision (Độ chính xác dương)", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.45, 1.03)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(data: np.lib.npyio.NpzFile, out_path: Path) -> None:
    y_true = data["y_true"]
    models_to_show = [
        ("GCN Baseline (Dot Product)", "scores_gcn_baseline", "Blues"),
        ("Improved GCN (Đề xuất)", "scores_improved_gcn", "Reds"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    classes = ["Không liên kết (0)", "Có liên kết (1)"]

    for ax, (title, key, cmap) in zip(axes, models_to_show):
        probs = data[key]
        y_pred = (probs >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=1055)
        ax.set_title(
            f"{title}\nPrec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes, fontsize=9.5)
        ax.set_yticklabels(classes, fontsize=9.5)
        ax.set_xlabel("Nhãn dự đoán", fontsize=10.5)
        ax.set_ylabel("Nhãn thực tế", fontsize=10.5)

        thresh = cm.max() * 0.55
        cell_names = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = val / cm[i].sum() * 100.0
                text_color = "white" if val > thresh else "#0f172a"
                ax.text(
                    j, i,
                    f"{cell_names[i][j]} = {val}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color=text_color, fontsize=11, fontweight="bold",
                )

    fig.suptitle(
        "Đối chiếu Ma trận nhầm lẫn: GCN Baseline vs Improved GCN (ngưỡng = 0.5)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bar(csv_path: Path, out_path: Path) -> None:
    methods, aucs, aps, f1s = [], [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            methods.append(row["method"])
            aucs.append(float(row["auc_roc"]))
            aps.append(float(row["ap"]))
            f1s.append(float(row["f1"]) if row["f1"] else np.nan)

    x = np.arange(len(methods))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    b1 = ax.bar(x - width, aucs, width, label="AUC-ROC", color="#2563eb")
    b2 = ax.bar(x, aps, width, label="Average Precision (AP)", color="#0ea5e9")
    f1_plot = [0.0 if np.isnan(v) else v for v in f1s]
    b3 = ax.bar(x + width, f1_plot, width, label="F1-score (GNN, ngưỡng 0.5)", color="#dc2626")

    for bars, vals in [(b1, aucs), (b2, aps), (b3, f1s)]:
        for bar, val in zip(bars, vals):
            if np.isnan(val):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.006,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
            )

    ax.set_title("So sánh hiệu năng 7 phương pháp trên tập Test Cora", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Giá trị chỉ số", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0.55, 0.98)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_study(csv_path: Path, out_path: Path) -> None:
    variants, aucs, aps, f1s = [], [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            variants.append(row["variant"])
            aucs.append(float(row["test_auc"]))
            aps.append(float(row["test_ap"]))
            f1s.append(float(row["test_f1"]))

    y = np.arange(len(variants))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.barh(y - height, aucs, height, label="Test AUC-ROC", color="#2563eb")
    b2 = ax.barh(y, aps, height, label="Test AP", color="#0ea5e9")
    b3 = ax.barh(y + height, f1s, height, label="Test F1-score", color="#dc2626")

    for bars in [b1, b2, b3]:
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(variants, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.65, 0.965)
    ax.set_xlabel("Giá trị chỉ số trên tập Test Cora", fontsize=11)
    ax.set_title("Kết quả Ablation Study — Đóng góp của từng khối trong Improved GCN", fontsize=12.8, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_degree_group_analysis(csv_path: Path, out_path: Path) -> None:
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    groups_raw = [
        ("Low degree (avg <= 2.5)", "Bậc thấp\n(avg ≤ 2.5)"),
        ("Medium degree (2.5 < avg <= 5.0)", "Bậc trung bình\n(2.5 < avg ≤ 5.0)"),
        ("High degree (avg > 5.0)", "Bậc cao\n(avg > 5.0)"),
    ]
    auc_methods = [
        ("Adamic-Adar", "#64748b"),
        ("GraphSAGE", "#0ea5e9"),
        ("GCN Baseline", "#2563eb"),
        ("GAT", "#f59e0b"),
        ("Improved GCN", "#dc2626"),
    ]
    f1_methods = [
        ("GraphSAGE", "#0ea5e9"),
        ("GCN Baseline", "#2563eb"),
        ("GAT", "#f59e0b"),
        ("Improved GCN", "#dc2626"),
    ]

    lookup = {(r["degree_group"], r["method"]): r for r in rows}
    x = np.arange(len(groups_raw))

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.7))

    # Panel 1: AUC-ROC theo nhóm bậc nút
    ax = axes[0]
    w1 = 0.15
    for idx, (m_name, color) in enumerate(auc_methods):
        vals = [float(lookup[(g_key, m_name)]["auc_roc"]) for g_key, _ in groups_raw]
        offset = (idx - (len(auc_methods) - 1) / 2) * w1
        bars = ax.bar(x + offset, vals, w1, label=m_name, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax.set_title("AUC-ROC theo nhóm bậc nút", fontsize=12, fontweight="bold", pad=34)
    ax.set_xticks(x)
    ax.set_xticklabels([g_disp for _, g_disp in groups_raw], fontsize=9.8)
    ax.set_ylabel("AUC-ROC", fontsize=10.5)
    ax.set_ylim(0.50, 1.03)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.3)

    # Panel 2: F1-score theo nhóm bậc nút (4 mô hình GNN)
    ax = axes[1]
    w2 = 0.18
    for idx, (m_name, color) in enumerate(f1_methods):
        vals = [float(lookup[(g_key, m_name)]["f1"]) for g_key, _ in groups_raw]
        offset = (idx - (len(f1_methods) - 1) / 2) * w2
        bars = ax.bar(x + offset, vals, w2, label=m_name, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, rotation=90)
    ax.set_title("F1-score theo nhóm bậc nút (nhóm GNN)", fontsize=12, fontweight="bold", pad=34)
    ax.set_xticks(x)
    ax.set_xticklabels([g_disp for _, g_disp in groups_raw], fontsize=9.8)
    ax.set_ylabel("F1-score (ngưỡng = 0.5)", fontsize=10.5)
    ax.set_ylim(0.50, 1.03)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=8.5)

    fig.suptitle("Phân tích hiệu năng theo nhóm nút bậc thấp / trung bình / cao (PI 3.1)", fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    for required in [PRED_NPZ, FULL_CSV, ABLATION_CSV, DEGREE_CSV]:
        if not required.exists():
            raise FileNotFoundError(f"Thiếu file dữ liệu đầu vào: {required}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(PRED_NPZ)

    outputs = [
        ("01_roc_curve_comparison.png", lambda p: plot_roc_curves(data, p)),
        ("02_pr_curve_comparison.png", lambda p: plot_pr_curves(data, p)),
        ("03_confusion_matrix_comparison.png", lambda p: plot_confusion_matrices(data, p)),
        ("04_model_comparison_bar.png", lambda p: plot_model_comparison_bar(FULL_CSV, p)),
        ("05_ablation_study.png", lambda p: plot_ablation_study(ABLATION_CSV, p)),
        ("06_degree_group_analysis.png", lambda p: plot_degree_group_analysis(DEGREE_CSV, p)),
    ]

    print("===== BẮT ĐẦU XUẤT 6 BIỂU ĐỒ BÁO CÁO (300 DPI) =====")
    for filename, fn in outputs:
        out_path = FIGURES_DIR / filename
        fn(out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Đã xuất: {out_path.name:<38s} ({size_kb:6.1f} KB)")

    print(f"\nHoàn tất! Toàn bộ biểu đồ đã lưu tại: {FIGURES_DIR}")


if __name__ == "__main__":
    main()

