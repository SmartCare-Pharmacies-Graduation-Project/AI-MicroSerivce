# 01 — Architecture

## Where this fits

```
Flutter App
   │
   ▼
.NET Backend   (auth, orders, users — system of record for business data)
   │   REST (JSON)            gRPC (protobuf, HTTP/2)
   ▼                          ▼
┌───────────────────────────────────────────────────────────────────┐
│ SmartCare-AI  (this repo — stateless, horizontally scalable)      │
│                                                                   │
│  rest   :5000   Flask + Gunicorn      ─┐                          │
│  grpc   :50051  grpcio server          ├─► same service layer     │
│  scheduler      MSSQL → vector sync   ─┘                          │
└───────────────────────────────────────────────────────────────────┘
   │
   ├──► MSSQL             read-only product catalogue
   ├──► Vector DB         Qdrant (prod) / FAISS (dev) — derived, rebuildable
   ├──► DDI GNN model     local inference, no network call
   ├──► YOLO model        local inference, no network call
   └──► OpenAI / OpenRouter / OCR.space   chat, Whisper, OCR
```

MSSQL is the source of truth for product data. The vector DB and the ML models are
all *derived* — delete the vector DB tomorrow and `python -m Jobs.rebuild_embeddings`
recreates it from MSSQL, losing no business data.

## One image, three front doors, one service layer

The same Docker image runs in several roles selected by `SERVICE_MODE`
(see [08](08-deployment-and-cicd.md)):

| `SERVICE_MODE` | Process | Port |
|---|---|---|
| `rest` (default) | Gunicorn + Flask | 5000 |
| `grpc` | `python -m App.grpc_api.server` | 50051 (+ metrics 9100) |
| `scheduler` | `python -m Jobs.sync_products --scheduler` | — |
| `sync` / `rebuild` | one-shot job, then exit | — |

REST and gRPC are **thin adapters**. Neither contains business logic: each validates
its input with the *same* Pydantic models, calls the *same* services through
`service_providers.py`, and maps the result to JSON or protobuf. A fix in a service
therefore fixes both transports, and the two cannot drift apart.

## Request flow

```
REST:  client ─► Gunicorn ─► request pipeline ─► Flask route ──┐
gRPC:  client ─► grpcio   ─► RequestInterceptor ─► Servicer ───┤
                                                               ▼
        request-id → auth (API key) → rate limit → feature flag → Pydantic validation
                                                               │
                                                               ▼
                          Service  (App/services/*)   ← business logic lives here only
                                                               │
                        ┌──────────────────────────────────────┼─────────────────────┐
                        ▼                                      ▼                     ▼
              Repository (vector DB, MSSQL)        ML model (App/ML/ai_models)   External API
```

The **request pipeline** is `App/api/middleware.py` (REST) and
`App/grpc_api/interceptors.py` (gRPC). They share the authenticator, rate limiter,
flags and metrics, so behaviour is identical on both transports:

1. assign / propagate a request id (`X-Request-ID` / `x-request-id`), put it in every log line
2. reject oversized bodies (REST: 413 before any route runs)
3. API-key auth — if the `api_auth` flag is on (health + `/metrics` are exempt)
4. per-client rate limit — if the `rate_limiting` flag is on
5. the route / RPC runs; errors map to one consistent status vocabulary
6. latency + outcome recorded in Prometheus, one structured access-log line written

Routes never import a concrete service class: they get an interface from
`service_providers.py`, which makes whole services mockable in one line.

## Why services are singletons, not per-request

Every ML-backed service wraps a loaded model — loading is the expensive part,
inference is comparatively cheap. `service_providers.py` caches each getter with
`@lru_cache(maxsize=1)`, and the *models themselves* are singletons too
(`get_embedding_model()`, `get_repo()`): before, search, voice search and the sync
job each built their own copy of the embedding model and their own vector-DB client.

At boot, `create_app()` warms the semantic-search stack. With `preload_app = True`
that happens once in Gunicorn's master before forking, so workers share the model
pages copy-on-write and no request pays a cold start. `/health/ready` reports
"not ready" until warm-up finishes. The gRPC server does the same and only flips its
health status to `SERVING` afterwards.

## Imports are lazy on purpose

`import App` is cheap: routes (and through them PyTorch, Ultralytics, faster-whisper…)
are imported inside `create_app()`, and concrete services inside each provider in
`service_providers.py`. Consequences you can rely on:

* scripts, the gRPC server, and unit tests can use `App.config`, `App.mlops`, … without booting Flask or loading a model;
* a missing `OPENAI_API_KEY` no longer crashes the whole app at import — only the feature that needs it, when it is first used;
* a deployment with a feature disabled never pays for that feature's libraries.

## Feature flags

Capabilities and platform behaviours are switchable without code changes — and,
via a mounted JSON file, **without a restart** and with percentage rollouts.
See [12 — Feature flags](12-feature-flags.md).

## Error handling convention

Clients never see raw exception text. Unexpected exceptions go through
`App.utils.exceptions.internal_error_response()`, which logs the full traceback
server-side under a short `error_id` and returns only `{"error", "message", "error_id"}`
(REST) or `INTERNAL` + `error_id` in the message (gRPC). Domain errors use the
`SmartCareException` hierarchy:

| Exception | REST | gRPC |
|---|---|---|
| `ValidationError` (bad input, non-medical query) | 400 | `INVALID_ARGUMENT` |
| missing/invalid API key | 401 | `UNAUTHENTICATED` |
| rate limited | 429 + `Retry-After` | `RESOURCE_EXHAUSTED` |
| `ModelUnavailableError`, disabled feature | 503 | `UNAVAILABLE` |
| anything else | 500 | `INTERNAL` |

## What's *not* here yet

`Docs/legacy/architecture.md` describes a planned `domain/` layer (deterministic
medical rule overrides) and a `pipelines/` layer. Neither exists; safety logic such
as the interaction-probability threshold lives in the relevant service today.
