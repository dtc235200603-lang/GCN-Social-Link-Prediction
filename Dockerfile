# ==============================================================================
# DOCKERFILE — GCN SOCIAL LINK PREDICTION (FASTAPI + PYTORCH CPU)
# Tương thích trực tiếp Hugging Face Spaces (Docker, 16GB RAM, port 7860)
# và Render Web Service (tự nhận biến PORT).
# ==============================================================================

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    LOW_MEMORY_MODE=1 \
    MAX_CACHED_DATASETS=1 \
    ENABLE_MODE2_TRAINING=1

# Tạo người dùng non-root chuẩn bảo mật Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 user

WORKDIR /app

# Cài đặt thư viện Web + PyTorch CPU gọn nhẹ trước để tận dụng Docker layer cache
COPY --chown=user:user requirements-web.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-web.txt

# Sao chép đúng mã nguồn, gói suy luận nhẹ (6.65 MB) và kết quả thực nghiệm thật
COPY --chown=user:user src/ ./src/
COPY --chown=user:user web/ ./web/
COPY --chown=user:user data/processed/web_bundle_cora.pt ./data/processed/web_bundle_cora.pt
COPY --chown=user:user data/processed/web_bundle_facebook.pt ./data/processed/web_bundle_facebook.pt
COPY --chown=user:user results/tables/ ./results/tables/
COPY --chown=user:user results/figures/ ./results/figures/

USER user

EXPOSE 8000

CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

