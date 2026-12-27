# Nghiên cứu cải tiến mô hình mạng tích chập đồ thị (GCN) trong dự đoán liên kết mạng xã hội

- **Sinh viên thực hiện:** Bùi Duy Quang — Mã SV: `DTC235200603` — Lớp: `CNTT K22L`
- **Giảng viên hướng dẫn:** ThS. Nguyễn Thị Tuyển — Bộ môn Khoa học máy tính, Khoa CNTT (ICTU)
- **Thời gian thực hiện:** 10 tuần (`12/11/2026 – 21/01/2027`)

---

## 1. Tổng quan dự án & Kết quả thực nghiệm chính

Đề tài nghiên cứu bài toán **Dự đoán liên kết (Link Prediction)** trên đồ thị mạng xã hội và đề xuất kiến trúc **Improved GCN** giữ nguyên lõi `GCNConv` kết hợp **3 khối cải tiến độc lập**:
1. **Khối 1 — Trọng số cạnh thích nghi đối xứng (`AdaptiveEdgeWeight`):** Học $w_{uv} \in (0.5, 1.5)$ trên không gian ẩn 64 chiều cho 2 lớp `GCNConv`.
2. **Khối 2 — Tổng hợp biểu diễn đa tầng (`Multi-Layer Aggregation`):** Trộn biểu diễn `0-hop / 1-hop / 2-hop` kèm `LayerNorm` và trọng số học được để giảm hiện tượng làm mịn quá mức (*over-smoothing*) và cải thiện dự đoán cho nút ít liên kết.
3. **Khối 3 — Bộ giải mã phi tuyến `Hadamard-MLP` & Đặc trưng cấu trúc cục bộ:** Phân loại trên vector $[\mathbf{z}_u \odot \mathbf{z}_v, \; |\mathbf{z}_u - \mathbf{z}_v|, \; \log(1+CN), \; \log(1+AA)]$.

### Bảng tóm tắt kết quả trên tập Test độc lập (`seed=42`, `Data Leakage = 0`)

| Bộ dữ liệu | Phương pháp | Test AUC-ROC | Test AP | Test Precision | Test Recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|
| **Cora** *(mạng trích dẫn thưa)* | Adamic-Adar (Heuristic tốt nhất) | `0.6924` | `0.6944` | — | — | — |
| | GraphSAGE (chuẩn hóa L2) | `0.8767` | `0.8791` | `0.6506` | `0.9441` | `0.7703` |
| | GCN Baseline | `0.8773` | `0.8788` | `0.6564` | `0.9450` | `0.7747` |
| | GAT (4 heads) | `0.8940` | `0.8884` | `0.6709` | `0.9526` | `0.7873` |
| | **Improved GCN (Đề xuất)** | **`0.9150`** | **`0.9156`** | **`0.8793`** | `0.7943` | **`0.8347`** |
| **SNAP ego-Facebook** *(mạng xã hội dày)* | GraphSAGE (chuẩn hóa L2) | `0.9787` | `0.9737` | `0.7158` | `0.9985` | `0.8338` |
| | GAT (4 heads) | `0.9825` | `0.9787` | `0.7766` | `0.9984` | `0.8736` |
| | GCN Baseline | `0.9897` | `0.9881` | `0.7932` | `0.9981` | `0.8839` |
| | Adamic-Adar (Heuristic tốt nhất) | `0.9921` | `0.9913` | — | — | — |
| | **Improved GCN (Đề xuất)** | **`0.9955`** | **`0.9943`** | **`0.9728`** | `0.9807` | **`0.9767`** |

### Kiểm chứng độ ổn định qua 5 hạt giống ngẫu nhiên (`seeds 42–46` trên Cora)
- **GCN Baseline:** `AUC = 0.8761 ± 0.0037` | `AP = 0.8791 ± 0.0017` | `Precision = 0.6582 ± 0.0067` | `F1 = 0.7753 ± 0.0066`
- **Improved GCN:** `AUC = 0.9109 ± 0.0054` | `AP = 0.9122 ± 0.0041` | `Precision = 0.8860 ± 0.0067` | `F1 = 0.8206 ± 0.0105`

---

## 2. Cấu trúc thư mục dự án

```text
GCN-Social-Link-Prediction/
├── data/
│   ├── processed/            # Gói suy luận nhẹ cho Web/Cloud (web_bundle_cora.pt, web_bundle_facebook.pt)
│   ├── raw/                  # Dữ liệu gốc (SNAP Facebook, file thật karate_club_1977.csv)
│   └── splits/               # Bộ chia khóa cứng (cora_split_seed42.pt, facebook_split_seed42.pt)
├── models/                   # 8 checkpoint đã huấn luyện (.pt) cho Cora và SNAP Facebook
├── notebooks/                # Script/Notebook chạy thực nghiệm trên Google Colab
├── results/
│   ├── figures/              # 11 biểu đồ chất lượng cao 300 DPI (01_*.png → 11_*.png)
│   ├── logs/                 # Điểm dự đoán thô (.npz)
│   └── tables/               # Bảng kết quả CSV (full_comparison_*, ablation, degree_group, multi_seed)
├── src/
│   ├── evaluation/           # Đánh giá Heuristic, đối chứng 7 mô hình, vẽ 11 biểu đồ chuẩn báo cáo
│   ├── models/               # gcn_baseline.py, graphsage_baseline.py, gat_baseline.py, improved_gcn.py
│   ├── preprocessing/        # prepare_facebook_dataset.py
│   ├── training/             # Huấn luyện GraphSAGE, GAT, Improved GCN, Ablation Study & 5-seed
│   └── utils/                # graph_features.py (CN/AA, chống Data Leakage), export_web_artifacts.py
├── web/
│   ├── app.py                # Ứng dụng FastAPI chính
│   ├── config.py             # Đọc biến môi trường (.env / Render / Clever Cloud)
│   ├── schemas.py            # Pydantic schemas
│   ├── services/             # model_manager (LRU + Lite), inference, custom_graph (lazy PyG), report, storage (SQLite/PostgreSQL)
│   ├── static/               # CSS, JS (Cytoscape.js + Chart.js + xuất CSV), karate_club_1977.csv (dữ liệu thật)
│   ├── templates/            # index.html (4 Tab Responsive + Hướng dẫn nhanh + Lịch sử dự đoán)
│   └── tests/                # test_web.py (Kiểm thử tự động toàn hệ thống)
├── .env.example              # Mẫu cấu hình biến môi trường (Localhost / Render / Clever Cloud)
├── .gitignore
├── requirements.txt          # Toàn bộ môi trường nghiên cứu trên Windows
├── requirements-web.txt      # Thư viện gọn nhẹ cho Web & Cloud Linux (Render + Clever Cloud)
└── README.md
```

---

## 3. Hướng dẫn chạy Website Demo trên máy cá nhân (Localhost)

### Bước 1: Mở PowerShell tại thư mục dự án
```powershell
cd "E:\Đồ án tốt nghiệp - Bùi Duy Quang\GCN-Social-Link-Prediction"
```

### Bước 2: Khởi động Website Localhost
```powershell
.\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt Chrome/Edge và truy cập: **http://127.0.0.1:8000**

### Các tính năng chính của Website Demo
- **Tab 1 — Khám phá & Dự đoán liên kết:** Đối chiếu trực tiếp GCN Baseline vs Improved GCN trên Cora & SNAP Facebook, trực quan hóa đồ thị Cytoscape.js (3 kiểu bố cục), kiểm tra cặp nút bất kỳ, xuất danh sách gợi ý `.csv` và bảng **Lịch sử dự đoán gần đây** lưu trực tiếp trong CSDL.
- **Tab 2 — Tải mạng xã hội tùy chỉnh:** Tải file `.csv/.txt` bên ngoài hoặc chạy thử bộ dữ liệu thật **Zachary's Karate Club (1977)** (34 thành viên, 78 liên kết), hỗ trợ phân tích cấu trúc nhanh và huấn luyện trực tuyến **Improved GCN (Chế độ 2)** chống Data Leakage, kèm xuất `.csv`.
- **Tab 3 — Báo cáo & Đánh giá thực nghiệm:** Biểu đồ tương tác Chart.js, bảng đối chứng 7 phương pháp, Ablation Study, phân tích theo bậc nút, bảng kiểm chứng 5 hạt giống và thư viện **11 biểu đồ 300 DPI** có Lightbox phóng to.
- **Tab 4 — Giới thiệu đề tài & Kiến trúc:** Tổng quan bài toán, quy trình chống Data Leakage và sơ đồ kiến trúc 3 khối của Improved GCN.

---

## 4. Kiến trúc sẵn sàng cho Cloud (Render + Clever Cloud)

- **Tối ưu RAM cho Render Free (512 MB):**
  - Đặt `LOW_MEMORY_MODE=1` và `MAX_CACHED_DATASETS=1` (xem [.env.example](.env.example)) để dùng 2 gói nhúng siêu nhẹ `data/processed/web_bundle_cora.pt` (1.91 MB) và `web_bundle_facebook.pt` (4.74 MB) — sai lệch AUC = `0.0000`.
  - `torch_geometric` được **nạp lười (lazy-import)** nên không chiếm RAM lúc khởi động server.
  - Dùng `requirements-web.txt` để cài đặt sạch trên môi trường Linux.
- **Tích hợp Cơ sở dữ liệu Clever Cloud (PostgreSQL):**
  - Khi để trống `DATABASE_URL` trên Localhost, hệ thống tự dùng SQLite (`data/processed/web_history.db`).
  - Khi điền `DATABASE_URL=postgresql://...` từ Clever Cloud, `StorageService` tự động chuyển sang ghi/đọc bảng `prediction_logs` trên PostgreSQL mà không cần sửa mã nguồn.

---

## 5. Chạy kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -u web/tests/test_web.py
```
Bộ kiểm thử xác minh giao diện 4 Tab, API suy luận, nhất quán 100% số liệu Cora (`0.8773 / 0.9150`), 11 biểu đồ, Upload bảo mật & Chế độ 2 trên Karate Club (1977), chế độ `LOW_MEMORY_MODE=1` (LRU cache), lazy-import PyG không nạp lúc boot và tầng lưu trữ lịch sử CSDL.
