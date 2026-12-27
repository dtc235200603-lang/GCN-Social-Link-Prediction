r"""
Tạo thư mục gọn nhẹ (< 12 MB, mọi tệp < 5 MB, không cần Git LFS)
để đẩy trực tiếp lên Hugging Face Spaces (Docker — 16 GB RAM, 2 vCPU).
Chạy bằng lệnh:
    .\.venv\Scripts\python.exe deploy/build_hf_space_folder.py
"""

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "deploy" / "hf_space_bundle"

HF_README = """---
title: GCN Social Link Prediction
emoji: 🔗
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# GCN Social Link Prediction — Demo & Research Studio

Ứng dụng trình diễn đồ án tốt nghiệp: **Nghiên cứu cải tiến mô hình mạng tích chập đồ thị (GCN) trong dự đoán liên kết mạng xã hội**.

- **Sinh viên thực hiện:** Bùi Duy Quang (`DTC235200603`, `CNTT K22L`, ICTU)
- **Giảng viên hướng dẫn:** ThS. Nguyễn Thị Tuyển
- **Công nghệ:** FastAPI • PyTorch • PyTorch Geometric • Cytoscape.js • Chart.js • PostgreSQL (Clever Cloud)
"""


def copy_clean_tree(src: Path, dst: Path) -> None:
    def ignore(_folder: str, names: list[str]) -> list[str]:
        return [n for n in names if n in {"__pycache__", ".pytest_cache", "tests"} or n.endswith((".pyc", ".db"))]

    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    (OUT_DIR / "README.md").write_text(HF_README.strip() + "\n", encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "Dockerfile", OUT_DIR / "Dockerfile")
    shutil.copy2(PROJECT_ROOT / "requirements-web.txt", OUT_DIR / "requirements-web.txt")

    copy_clean_tree(PROJECT_ROOT / "src", OUT_DIR / "src")
    copy_clean_tree(PROJECT_ROOT / "web", OUT_DIR / "web")
    copy_clean_tree(PROJECT_ROOT / "results" / "tables", OUT_DIR / "results" / "tables")
    copy_clean_tree(PROJECT_ROOT / "results" / "figures", OUT_DIR / "results" / "figures")

    proc_dst = OUT_DIR / "data" / "processed"
    proc_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("web_bundle_cora.pt", "web_bundle_facebook.pt"):
        shutil.copy2(PROJECT_ROOT / "data" / "processed" / fn, proc_dst / fn)

    files = [p for p in OUT_DIR.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    max_file = max(files, key=lambda p: p.stat().st_size)
    max_mb = max_file.stat().st_size / (1024 * 1024)
    assert max_mb < 10.0, f"Co tep vuot nguong 10 MB cua HF Spaces: {max_file} ({max_mb:.2f} MB)"

    print(f"[PASS] Da tao thu muc deploy HF Spaces: {OUT_DIR}")
    print(f"Tong so tep: {len(files)} | Tong dung luong: {total_mb:.2f} MB | Tep lon nhat: {max_file.name} ({max_mb:.2f} MB < 10 MB)")


if __name__ == "__main__":
    main()
