# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /build

# Install system dependencies needed for psycopg, pdf2image, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    poppler-utils \
    tesseract-ocr \
    libtesseract-dev \
    libleptonica-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Docling runs on CPU in this application. Install PyTorch from its CPU wheel
# index first so the general dependency resolver does not pull CUDA runtimes.
RUN pip install --no-cache-dir --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1+cpu torchvision==0.29.1+cpu
ENV PYTHONPATH=/install/lib/python3.10/site-packages
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.10-slim

WORKDIR /app

# Copy only runtime system libs needed (poppler for pdf2image)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libgl1 \
    libglib2.0-0t64 \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-all \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

# Copy application code
COPY main.py .
COPY app/ app/

# Create a non-root user with a writable home directory. Docling and
# Hugging Face cache downloaded layout models under $HOME/.cache.
RUN groupadd -r appuser && useradd -r -m -d /home/appuser -g appuser appuser
RUN mkdir -p /home/appuser/.cache \
    && chown -R appuser:appuser /home/appuser /app

USER appuser

EXPOSE ${PORT:-8000}

# Production: single worker by default; scale via k8s replicas / docker compose scale
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
