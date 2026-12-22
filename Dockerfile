# Máy chủ web (API + UI, không GPU). Chạy được trên Railway / Render / docker compose.
# Chế độ remote (PROCESSING_MODE=remote): việc nặng do máy có GPU chạy `python -m src.worker` làm, xem docs/deploy-railway.md

# ---- Stage 1: Build ----
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
# venv ở /opt/venv (không phải /root/.local: người dùng appuser không đọc được /root)
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---- Stage 2: Production ----
FROM python:3.11-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

# Security: run as non-root user (Railway: volume thuộc root -> đặt RAILWAY_RUN_UID=0, xem docs/deploy-railway.md)
RUN useradd -m appuser

# Copy application code (chown ngay khi chép: không nhân đôi lớp ảnh như RUN chown -R)
COPY --chown=appuser:appuser . .

# SAM 2.1 tiny (ONNX, 120 MB) cho công cụ "Chọn vật" chạy CPU trên máy chủ web. Tải lỗi thì không chặn build:
# công cụ tự dùng GrabCut thay thế.
RUN python scripts/download_sam_onnx.py --model tiny || echo "Không tải được SAM ONNX, Chọn vật dùng GrabCut"

# Create data directory with correct ownership
RUN mkdir -p /app/data && chown appuser:appuser /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", \"8000\")}/health')" || exit 1

# PORT: Railway / Render đặt cổng qua biến môi trường. --proxy-headers: đứng sau proxy HTTPS của nền tảng
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
