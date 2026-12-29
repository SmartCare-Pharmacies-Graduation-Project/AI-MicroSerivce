#!/bin/sh
# Mode-aware container health probe (used by the Dockerfile HEALTHCHECK).
set -eu
case "${SERVICE_MODE:-rest}" in
    rest) exec curl -fsS --max-time 4 "http://127.0.0.1:${PORT:-5000}/api/v1/health/ready" >/dev/null ;;
    grpc) exec python scripts/grpc_healthcheck.py ;;
    *)    exit 0 ;;   # one-shot / scheduler roles have no port to probe
esac
