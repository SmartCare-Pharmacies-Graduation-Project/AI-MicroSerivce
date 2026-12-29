# 13 — Observability & Security

## Logging

* Configured **once**, on the root logger (`App/observability/logger.py`). Every module and third-party library share
  the same handlers (previously each module added its own console + rotating-file handlers to the same log file).
* `LOG_FORMAT=json` ⇒ one JSON object per line; the Docker image defaults to JSON on stdout. Fields: `ts, level, logger, func,
  request_id, message`, plus structured extras such as `method, path, status, duration_ms, client`.
* **`request_id`** is on every line of a request — from `X-Request-ID` (REST) / `x-request-id` (gRPC) or generated. To follow
  one request: filter your log store by that id; the client gets it back in the response header / trailing metadata.
* Errors: a 500 logs the traceback under an `error_id` and returns only the id. Tell users to quote the `error_id`.
* Health-check noise is not logged.

## Metrics (Prometheus)

REST: `GET /metrics` (aggregated across Gunicorn workers via `PROMETHEUS_MULTIPROC_DIR`, verified with 2 workers).
gRPC: `:9100/metrics` (its own process). Endpoint labels are **route templates** (`/api/v1/semantic-search`), never raw
URLs — no label explosion.

| Metric | Labels | |
|---|---|---|
| `smartcare_http_requests_total` | method, endpoint, status | REST throughput / errors |
| `smartcare_http_request_duration_seconds` | method, endpoint | REST latency histogram |
| `smartcare_http_requests_in_progress` | | concurrency |
| `smartcare_grpc_requests_total` / `_duration_seconds` | method, code / method | gRPC |
| `smartcare_ml_inference_seconds` | model (`embedding`,`intent`,`yolo`) | time inside each model |
| `smartcare_cache_events_total` | cache, event | hit ratio |
| `smartcare_intent_decisions_total` | decision | quality / drift ([11](11-mlops.md)) |
| `smartcare_search_top_score` | histogram | quality / drift |
| `smartcare_rate_limited_total`, `smartcare_auth_failures_total` | transport | abuse signals |
| `smartcare_sync_runs_total`, `_items_total`, `_last_success_timestamp_seconds` | result / outcome | index freshness |
| `smartcare_build_info` | version, git_sha | which build is running |

Alert rules: `deploy/prometheus/alerts.yml` (availability, 5xx rate, p95 latency, intent-reject ratio, top-score drop,
cache hit ratio, sync stale/skipping, auth-failure spike). Run the stack with `docker compose --profile observability up`
(Prometheus on :9090, Grafana on :3000 — add Prometheus as a data source at `http://prometheus:9090`).

**`/metrics` is unauthenticated** (Prometheus can't send an app key). Don't route it through your public gateway; scrape over the
internal network.

## Authentication

Enable with the `api_auth` flag + `API_KEYS`. Applies to REST (all but `/health*` and `/metrics`) and gRPC (all but health and
reflection).

```bash
# generate a key and the hash you can store instead of the plaintext
python -c "import secrets,hashlib; k=secrets.token_urlsafe(32); print('KEY ', k); print('HASH', hashlib.sha256(k.encode()).hexdigest())"
API_KEYS="dotnet-backend:sha256:<HASH>,mobile-bff:sha256:<HASH2>"
```
Clients send `X-API-Key: <KEY>` or `Authorization: Bearer <KEY>` (gRPC: the same as metadata). Properties:

* Keys are compared by SHA-256 digest in **constant time** against every configured key (no early exit).
* Named clients (`name:…`) appear in logs and are the rate-limit identity.
* **Fail-closed:** `api_auth` on with no keys configured rejects everything (and logs an error at boot).
* Rotate by listing old and new keys together, moving clients, then removing the old one — it's a restart-time setting.
* This is shared-secret authentication between *services*. End-user authentication stays in the .NET backend.

## Rate limiting

Enable with the `rate_limiting` flag; `RATE_LIMIT_PER_MINUTE` (sustained) and `RATE_LIMIT_BURST` (bucket size).
Token bucket per client: the API-key name if authenticated, else the caller IP (`TRUST_PROXY_HEADERS=true` to use the first
`X-Forwarded-For` hop — only behind a proxy you control, or clients can spoof it). The client table is bounded (LRU).

**Caveat — it is per process.** With 4 Gunicorn workers a client can use ~4× the limit (this was measured: burst 10 × 2 workers
allowed 20). Treat it as an abuse brake. For an exact global limit enforce it at the gateway/ingress, or back
`TokenBucketLimiter` with Redis (same `check()` signature).

## Other protections in place

* Request-size cap (`MAX_UPLOAD_MB`, default 25) rejected before any route runs → 413.
* Responses carry `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.
* No raw exception text to clients (see [01](01-architecture.md#error-handling-convention)).
* Container runs as a non-root user; Trivy scan gates the Docker Hub push; Dependabot watches pip/Docker/Actions.
* Model files are hash-pinned ([11](11-mlops.md)).
* gRPC TLS available; reflection can be disabled (`GRPC_ENABLE_REFLECTION=false`).
* Startup warnings for risky production config (default `SECRET_KEY`, FAISS in prod, no API keys).

## Known gaps

* No per-user authorisation or audit trail — this service trusts its (authenticated) caller.
* Auth is off by default for backward compatibility. **Turn it on in any environment reachable by anything other than the
  .NET backend.**
* The chat/voice endpoints spend money on third-party APIs; combine auth + rate limiting + the kill-switch flags.
* Not a medical device: outputs are advisory (see the README).
