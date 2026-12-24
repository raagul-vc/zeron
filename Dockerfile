FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY sandbox /app/sandbox
COPY scripts /app/scripts
# Pretrained anomaly model / graph embeddings, if trained locally (git-ignored; folder always exists)
COPY models /app/models
COPY --from=frontend-builder /frontend/dist /app/frontend/dist
COPY .env.example /app/.env.example

# Runtime state (SQLite, knowledge graph, datasets) and the self-healing sandbox are written at
# runtime. Some hosts (e.g. Hugging Face Spaces) run the container as a non-root user (UID 1000).
RUN mkdir -p /app/data/datasets && chmod -R a+rwX /app/data /app/sandbox

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/health')"

# PORT is injected by PaaS hosts such as Render; defaults to 8000 locally
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
