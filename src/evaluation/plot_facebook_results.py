import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
LOGS_DIR = PROJECT_ROOT / "results" / "logs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

HEUR_FB_CSV = TABLES_DIR / "heuristics_facebook_results.csv"
GNN_FB_CSV = TABLES_DIR / "gnn_facebook_results.csv"
FULL_FB_CSV = TABLES_DIR / "full_comparison_facebook.csv"
FULL_CORA_CSV = TABLES_DIR / "full_comparison_cora.csv"
FB_NPZ = LOGS_DIR / "facebook_gnn_test_predictions.npz"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def merge_facebook_table() -> list[dict]:
    """Gộp 3 Heuristic + 4 GNN thành bảng tổng hợp 7 phương pháp trên SNAP Facebook."""
    heur_map = {}
    with open(HEUR_FB_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            heur_map[r["method"]] = r

    gnn_map = {}
    with open(GNN_FB_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gnn_map[r["method"]] = r

    ordered_methods = [
        ("Jaccard", "Heuristic"),
        ("Common Neighbors", "Heuristic"),
        ("Adamic-Adar", "Heuristic"),
        ("GraphSAGE", "GNN"),
        ("GCN Baseline", "GNN"),
        ("GAT", "GNN"),
        ("Improved GCN", "GNN"),
    ]

    merged = []
    for name, group in ordered_methods:
        if group == "Heuristic":
            r = heur_map[name]
            merged.append({
                "method": name,
                "group": group,
                "params": "0",
                "auc_roc": r["auc_roc"],
                "ap": r["ap"],
                "accuracy": "",
                "precision": "",
                "recall": "",
                "f1": "",
                "p_at_100": r["p_at_100"],
                "p_at_500": r["p_at_500"],
                "r_at_100": r["r_at_100"],
                "r_at_500": r["r_at_500"],
            })
        else:
            r = gnn_map[name]
            merged.append({
                "method": name,
                "group": group,
                "params": r["params"],
                "auc_roc": r["test_auc"],
                "ap": r["test_ap"],
                "accuracy": r["test_accuracy"],
                "precision": r["test_precision"],
                "recall": r["test_recall"],
                "f1": r["test_f1"],
                "p_at_100": r["p_at_100"],
                "p_at_500": r["p_at_500"],
                "r_at_100": r["r_at_100"],
                "r_at_500": r["r_at_500"],
            })

    FULL_FB_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method", "group", "params", "auc_roc", "ap",
        "accuracy", "precision", "recall", "f1",
        "p_at_100", "p_at_500", "r_at_100", "r_at_500",
    ]
    with open(FULL_FB_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    return merged


def plot_facebook_model_comparison(rows: list[dict], out_path: Path) -> None:
    methods = [r["method"] for r in rows]
    aucs = [float(r["auc_roc"]) for r in rows]
    aps = [float(r["ap"]) for r in rows]
    f1s = [float(r["f1"]) if r["f1"] else np.nan for r in rows]

    x = np.arange(len(methods))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11.4, 5.6))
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
                val + 0.004,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", rotation=90,
            )

    ax.set_title("So sánh hiệu năng 7 phương pháp trên tập Test SNAP ego-Facebook", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Giá trị chỉ số", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0.75, 1.055)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, fontsize=9.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_facebook_confusion_matrices(npz_path: Path, out_path: Path) -> None:
    data = np.load(npz_path)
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

        ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=17646)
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
                    f"{cell_names[i][j]} = {val:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color=text_color, fontsize=10.5, fontweight="bold",
                )

    fig.suptitle(
        "Đối chiếu Ma trận nhầm lẫn trên SNAP Facebook: GCN Baseline vs Improved GCN",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cora_vs_facebook_summary(cora_csv: Path, fb_rows: list[dict], out_path: Path) -> None:
    cora_map = {}
    with open(cora_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cora_map[r["method"]] = r
    fb_map = {r["method"]: r for r in fb_rows}

    methods_auc = ["Jaccard", "Common Neighbors", "Adamic-Adar", "GraphSAGE", "GCN Baseline", "GAT", "Improved GCN"]
    methods_f1 = ["GraphSAGE", "GCN Baseline", "GAT", "Improved GCN"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Panel 1: AUC-ROC trên Cora vs SNAP Facebook
    ax = axes[0]
    x = np.arange(len(methods_auc))
    w = 0.36
    cora_aucs = [float(cora_map[m]["auc_roc"]) for m in methods_auc]
    fb_aucs = [float(fb_map[m]["auc_roc"]) for m in methods_auc]

    b1 = ax.bar(x - w / 2, cora_aucs, w, label="Cora (mạng trích dẫn thưa)", color="#2563eb")
    b2 = ax.bar(x + w / 2, fb_aucs, w, label="SNAP Facebook (mạng xã hội dày)", color="#dc2626")

    for bars in [b1, b2]:
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax.set_title("AUC-ROC: Cora vs SNAP ego-Facebook", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods_auc, rotation=20, ha="right", fontsize=9.2)
    ax.set_ylabel("Test AUC-ROC", fontsize=10.5)
    ax.set_ylim(0.55, 1.09)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.0)

    # Panel 2: F1-score (4 GNN) trên Cora vs SNAP Facebook
    ax = axes[1]
    x2 = np.arange(len(methods_f1))
    cora_f1s = [float(cora_map[m]["f1"]) for m in methods_f1]
    fb_f1s = [float(fb_map[m]["f1"]) for m in methods_f1]

    b3 = ax.bar(x2 - w / 2, cora_f1s, w, label="Cora (mạng trích dẫn thưa)", color="#2563eb")
    b4 = ax.bar(x2 + w / 2, fb_f1s, w, label="SNAP Facebook (mạng xã hội dày)", color="#dc2626")

    for bars in [b3, b4]:
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title("F1-score (nhóm GNN): Cora vs SNAP ego-Facebook", fontsize=12, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(methods_f1, rotation=12, ha="right", fontsize=9.5)
    ax.set_ylabel("Test F1-score (ngưỡng = 0.5)", fontsize=10.5)
    ax.set_ylim(0.65, 1.06)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.0)

    fig.suptitle("Tổng kết khả năng tổng quát hóa: Improved GCN đứng #1 trên cả 2 loại đồ thị", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    for req in [HEUR_FB_CSV, GNN_FB_CSV, FULL_CORA_CSV, FB_NPZ]:
        if not req.exists():
            raise FileNotFoundError(f"Thiếu file đầu vào: {req}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fb_rows = merge_facebook_table()
    print(f"Đã tạo bảng tổng hợp 7 phương pháp Facebook: {FULL_FB_CSV}")

    outputs = [
        ("07_facebook_model_comparison.png", lambda p: plot_facebook_model_comparison(fb_rows, p)),
        ("08_facebook_confusion_matrix.png", lambda p: plot_facebook_confusion_matrices(FB_NPZ, p)),
        ("09_cora_vs_facebook_summary.png", lambda p: plot_cora_vs_facebook_summary(FULL_CORA_CSV, fb_rows, p)),
    ]

    print("\n===== XUẤT 3 BIỂU ĐỒ SNAP FACEBOOK & TỔNG KẾT (300 DPI) =====")
    for filename, fn in outputs:
        out_path = FIGURES_DIR / filename
        fn(out_path)
        print(f"Đã xuất: {out_path.name:<38s} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

