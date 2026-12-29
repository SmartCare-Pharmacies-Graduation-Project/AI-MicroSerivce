#!/bin/sh
# Container entrypoint: picks the process to run from SERVICE_MODE.
#
#   rest       (default) Gunicorn + Flask REST API
#   grpc       gRPC server
#   scheduler  daily MSSQL -> vector DB sync loop (run exactly ONE of these)
#   sync       one-shot incremental sync     (extra args are passed through, e.g. --full)
#   rebuild    one-shot full re-embedding
#   anything else is executed as a command:  docker run IMAGE python -m pytest
set -eu

MODE="${SERVICE_MODE:-rest}"

# Models were baked into the image at build time -> never touch the network at runtime.
if [ -f /opt/hf/.baked ] && [ -z "${HF_HUB_OFFLINE:-}" ]; then
    export HF_HUB_OFFLINE=1
fi

case "$MODE" in
    rest)
        # Prometheus multiprocess mode needs a clean, writable directory *before* gunicorn starts.
        : "${PROMETHEUS_MULTIPROC_DIR:=/tmp/prometheus}"
        export PROMETHEUS_MULTIPROC_DIR
        mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
        find "$PROMETHEUS_MULTIPROC_DIR" -mindepth 1 -delete
        exec gunicorn -c gunicorn_conf.py wsgi:application
        ;;
    grpc)
        # Single process: the default (non-multiprocess) metrics registry is the right one.
        unset PROMETHEUS_MULTIPROC_DIR
        exec python -m App.grpc_api.server
        ;;
    scheduler)
        unset PROMETHEUS_MULTIPROC_DIR
        exec python -m Jobs.sync_products --scheduler
        ;;
    sync)
        unset PROMETHEUS_MULTIPROC_DIR
        exec python -m Jobs.sync_products "$@"
        ;;
    rebuild)
        unset PROMETHEUS_MULTIPROC_DIR
        exec python -m Jobs.rebuild_embeddings
        ;;
    *)
        exec "$MODE" "$@"
        ;;
esac
