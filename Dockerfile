# syntax=docker/dockerfile:1.7
#
# SmartCare-AI — one image, several roles (SERVICE_MODE):
#   rest       Flask API behind Gunicorn            (default, port 5000)
#   grpc       gRPC API                             (port 50051, metrics 9100)
#   scheduler  daily MSSQL -> vector DB sync loop   (run exactly one)
#   sync       one-shot incremental sync, then exit (cron / CI)
#   rebuild    one-shot full re-embedding, then exit
# See docker/entrypoint.sh.
#
# Build args:
#   BAKE_MODELS=true|false  download the Hugging Face model at build time so the
#                           container starts offline and fast (default true)
#   APP_VERSION, GIT_SHA    stamped into /health and the build_info metric

# bookworm is pinned on purpose: the Microsoft ODBC apt repo below is the Debian 12
# one, and the unpinned `-slim` tag has since moved to a newer Debian release.
ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ── Builder ──────────────────────────────────────────────────────────────────
FROM ${PYTHON_IMAGE} AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch first, from the PyTorch index (the PyPI wheel drags in ~3 GB of CUDA libraries).
RUN pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu

# Dependencies change far less often than code, so they get their own cached layer.
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt

# Generate the gRPC stubs (grpcio-tools is only needed here, not in the final image).
COPY proto ./proto
COPY scripts/gen_proto.py ./scripts/gen_proto.py
RUN pip install grpcio-tools==1.76.0 \
    && mkdir -p App/grpc_api \
    && python scripts/gen_proto.py \
    && pip uninstall -y grpcio-tools

# Bake the embedding model into the image (see BAKE_MODELS above).
ARG BAKE_MODELS=true
ARG EMBEDDING_MODEL_NAME=intfloat/e5-small
ARG EMBEDDING_MODEL_REVISION=main
ENV EMBEDDING_MODEL_NAME=${EMBEDDING_MODEL_NAME} \
    EMBEDDING_MODEL_REVISION=${EMBEDDING_MODEL_REVISION}
# Only what download_models.py imports (App/__init__ is import-light by design), so
# editing application code does not invalidate this expensive layer.
COPY App/__init__.py App/version.py ./App/
COPY App/config ./App/config
COPY App/observability ./App/observability
COPY scripts/download_models.py ./scripts/download_models.py
RUN mkdir -p /opt/hf && if [ "$BAKE_MODELS" = "true" ]; then \
        HF_HOME=/opt/hf python scripts/download_models.py && touch /opt/hf/.baked; \
    fi

# ── Runtime ──────────────────────────────────────────────────────────────────
FROM ${PYTHON_IMAGE} AS runtime

# libxrender1 / libxext6 / libsm6: rdkit.  libgl1 / libglib2.0-0: OpenCV (ultralytics).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libgl1 libxrender1 libxext6 libsm6 \
        curl gnupg unixodbc \
    && rm -rf /var/lib/apt/lists/*

# Microsoft ODBC driver 17 (MSSQL = system of record).
RUN curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

ARG APP_VERSION=dev
ARG GIT_SHA=unknown
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QT_QPA_PLATFORM=offscreen \
    HF_HOME=/opt/hf \
    APP_VERSION=${APP_VERSION} \
    GIT_SHA=${GIT_SHA} \
    LOG_FORMAT=json \
    LOG_TO_FILE=false \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
ENV PATH="/opt/venv/bin:$PATH"

# Application code (see .dockerignore for what is excluded), then the generated gRPC stubs.
COPY . .
COPY --from=builder /app/App/grpc_api/generated ./App/grpc_api/generated

RUN chmod +x docker/entrypoint.sh docker/healthcheck.sh \
    && groupadd --system app && useradd --system --gid app --home-dir /app app \
    && mkdir -p /tmp/prometheus && chown -R app:app /app /tmp/prometheus /opt/hf
USER app

EXPOSE 5000 50051 9100

# Mode-aware: REST -> /health/ready, gRPC -> grpc.health.v1, jobs -> always healthy.
# start-period is generous because the embedding model is loaded before readiness.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD ["docker/healthcheck.sh"]

ENTRYPOINT ["docker/entrypoint.sh"]
CMD []
