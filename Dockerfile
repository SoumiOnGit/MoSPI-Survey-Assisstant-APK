# MoSPI Survey Assistant - cloud-only image.
#
# No local inference: embeddings run on ONNX Runtime with the exported
# all-MiniLM-L6-v2, generation and Hindi translation go to Groq over HTTPS.
# There is no torch, no sentence-transformers, no Ollama binary.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# onnxruntime and faiss-cpu load libgomp at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Code, indexes, processed chunks and the official manuals (private image).
COPY backend ./backend
COPY data ./data
COPY models ./models

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV MOSPI_INDEX_DIR=/app/data/index/hybrid_v1 \
    MOSPI_PROCESSED_DIR=/app/data/processed \
    MOSPI_ONNX_MODEL_DIR=/app/models/onnx/minilm \
    MOSPI_EMBEDDING_BACKEND=onnx

EXPOSE 8000

# One worker: the app has an in-process generation queue and its own cache.
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-keep-alive 75"]
