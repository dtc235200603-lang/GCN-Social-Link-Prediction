import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

FIGURE_CATALOG = [
    {
        "filename": "01_roc_curve_comparison.png",
        "title": "Đường cong ROC — Tập Test Cora",
        "dataset": "Cora",
        "caption": "Improved GCN (AUC = 0.9150) nằm cao hơn toàn bộ 6 phương pháp đối chứng trên suốt dải ngưỡng.",
    },
    {
        "filename": "02_pr_curve_comparison.png",
        "title": "Đường cong Precision-Recall — Tập Test Cora",
        "dataset": "Cora",
        "caption": "Improved GCN (AP = 0.9156) duy trì độ chính xác vượt trội đặc biệt ở vùng Recall từ 0.4 đến 0.9.",
    },
    {
        "filename": "03_confusion_matrix_comparison.png",
        "title": "Ma trận nhầm lẫn — GCN Baseline vs Improved GCN (Cora)",
        "dataset": "Cora",
        "caption": "Số dự đoán dương tính giả (FP) giảm 78%: từ 522 cặp ở GCN Baseline xuống chỉ còn 115 cặp.",
    },
    {
        "filename": "04_model_comparison_bar.png",
        "title": "So sánh tổng hợp 7 phương pháp trên Cora",
        "dataset": "Cora",
        "caption": "Improved GCN dẫn đầu đồng thời cả AUC-ROC (0.9150), AP (0.9156) và F1-score (0.8347).",
    },
    {
        "filename": "05_ablation_study.png",
        "title": "Ablation Study — Đóng góp từng khối trong Improved GCN",
        "dataset": "Cora",
        "caption": "Loại bỏ bất kỳ khối nào đều làm giảm AUC, AP và F1; riêng lõi GNN không dùng CN/AA vẫn đạt AUC 0.9038 > GAT.",
    },
    {
        "filename": "06_degree_group_analysis.png",
        "title": "Phân tích hiệu năng theo nhóm bậc nút (PI 3.1 — Cora)",
        "dataset": "Cora",
        "caption": "Improved GCN tạo cách biệt lớn nhất ở nhóm nút bậc thấp / ít kết nối (+6.72% AUC, +10.91% F1 so với GCN gốc).",
    },
    {
        "filename": "07_facebook_model_comparison.png",
        "title": "So sánh 7 phương pháp trên SNAP ego-Facebook",
        "dataset": "SNAP Facebook",
        "caption": "Trên mạng xã hội thực tế dày, các GNN cơ sở thua Adamic-Adar (0.9921), nhưng Improved GCN thắng tất cả (0.9955).",
    },
    {
        "filename": "08_facebook_confusion_matrix.png",
        "title": "Ma trận nhầm lẫn — GCN Baseline vs Improved GCN (Facebook)",
        "dataset": "SNAP Facebook",
        "caption": "Số dự đoán dương tính giả (FP) giảm gần 10 lần: từ 4.591 cặp ở GCN Baseline xuống chỉ còn 484 cặp.",
    },
    {
        "filename": "09_cora_vs_facebook_summary.png",
        "title": "Tổng kết khả năng tổng quát hóa: Cora vs SNAP ego-Facebook",
        "dataset": "Tổng hợp",
        "caption": "Improved GCN là mô hình duy nhất đứng số 1 trên cả mạng trích dẫn thưa (Cora) lẫn mạng xã hội dày (Facebook).",
    },
    {
        "filename": "10_degree_distribution_cora_vs_facebook.png",
        "title": "Phân bố bậc nút Log-Log (Power-Law) — Cora vs SNAP Facebook",
        "dataset": "Tổng hợp",
        "caption": "Cả hai đồ thị đều có phân bố bậc lệch phải tuân theo quy luật lũy thừa (ít nút trung tâm bậc rất cao, đa số nút bậc thấp).",
    },
    {
        "filename": "11_improved_gcn_internals_and_tsne.png",
        "title": "Trực quan hóa t-SNE (7 chủ đề Cora) & Trọng số thích nghi nội tại",
        "dataset": "Cora",
        "caption": "Không gian nhúng t-SNE phân tách rõ 7 chủ đề dù chỉ huấn luyện không giám sát nhãn lớp; biểu đồ phải cho thấy Improved GCN tự tăng nhẹ trọng số tầng 1 (~1.038), hạ trọng số tầng 2 (~0.859) và trộn đều 0/1/2-hop để chống over-smoothing.",
    },
]


class ReportService:
    """Đọc trực tiếp bảng CSV và danh sách biểu đồ thực nghiệm từ results/ để nhất quán 100% với báo cáo."""

    @staticmethod
    def _read_csv_rows(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def get_full_report(self) -> dict:
        cora_comparison = self._read_csv_rows(TABLES_DIR / "full_comparison_cora.csv")
        facebook_comparison = self._read_csv_rows(TABLES_DIR / "full_comparison_facebook.csv")
        ablation_cora = self._read_csv_rows(TABLES_DIR / "ablation_study_cora.csv")
        degree_cora = self._read_csv_rows(TABLES_DIR / "degree_group_analysis_cora.csv")
        facebook_stats = self._read_csv_rows(TABLES_DIR / "facebook_dataset_stats.csv")
        multi_seed_cora = self._read_csv_rows(TABLES_DIR / "multi_seed_cora.csv")

        figures = []
        for item in FIGURE_CATALOG:
            fpath = FIGURES_DIR / item["filename"]
            if fpath.exists():
                figures.append({
                    **item,
                    "url": f"/figures/{item['filename']}",
                    "size_kb": round(fpath.stat().st_size / 1024.0, 1),
                })

        return {
            "tables": {
                "cora_comparison": cora_comparison,
                "facebook_comparison": facebook_comparison,
                "ablation_cora": ablation_cora,
                "degree_cora": degree_cora,
                "facebook_stats": facebook_stats,
                "multi_seed_cora": multi_seed_cora,
            },
            "figures": figures,
        }

