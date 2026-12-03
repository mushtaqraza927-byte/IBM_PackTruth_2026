# ── PackTruth – Production Dockerfile ─────────────────────────────────────────
# Multi-stage build: install dependencies first to maximise layer caching.
#
# Build:
#   docker build -t packtruth:latest .
#
# Run (local dev):
#   docker run -p 8501:8501 packtruth:latest
#
# Run (with persistent DB volume):
#   docker run -p 8501:8501 -v packtruth_data:/app/packtruth/data packtruth:latest

FROM python:3.11-slim AS base

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (cached layer) ────────────────────────────────────────
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ─────────────────────────────────────────────────────────
# Copy only what the application needs; .dockerignore excludes dev / test files
COPY packtruth/ ./packtruth/
COPY packtruth_master_analytics-v3.csv ./

# ── Create data directory for SQLite database ──────────────────────────────────
RUN mkdir -p /app/packtruth/data

# ── Streamlit configuration ────────────────────────────────────────────────────
# Disable telemetry and set a fixed port
RUN mkdir -p /root/.streamlit
COPY .streamlit/config.toml /root/.streamlit/config.toml 2>/dev/null || true

# Provide a minimal inline config if .streamlit/config.toml is not present
RUN printf '[server]\nport = 8501\nheadless = true\nenableCORS = false\nenableXsrfProtection = true\n\n[browser]\ngatherUsageStats = false\n' \
    > /root/.streamlit/config.toml

# ── Non-root user for security ─────────────────────────────────────────────────
RUN groupadd -r packtruth && useradd -r -g packtruth packtruth \
    && chown -R packtruth:packtruth /app /root/.streamlit
USER packtruth

# ── Expose Streamlit port ──────────────────────────────────────────────────────
EXPOSE 8501

# ── Health-check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# ── Entry point ────────────────────────────────────────────────────────────────
ENTRYPOINT ["python", "-m", "streamlit", "run", "packtruth/app.py", \
            "--server.port=8501", "--server.address=0.0.0.0"]
