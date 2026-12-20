# Lean CPU-only Docker image for DocuQuery RAG (local Docker & Hugging Face Spaces compatible)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Install minimal system libs (curl for container healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Run as non-root user (uid 1000 matches Hugging Face Spaces default)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install CPU-only PyTorch first to avoid pulling large CUDA wheels
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies before copying source for layer caching
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy project code, Streamlit theme, and sample document
COPY --chown=appuser:appuser .streamlit/ ./.streamlit/
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser sample_docs/ ./sample_docs/
COPY --chown=appuser:appuser app.py .

RUN mkdir -p /home/appuser/.cache/huggingface && chown -R appuser:appuser /home/appuser

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
