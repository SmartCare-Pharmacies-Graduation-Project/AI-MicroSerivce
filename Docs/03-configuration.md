# 03 — Configuration

Everything is environment-variable driven (12-factor). `python-dotenv` loads `.env` at
start-up; `App/config/base.py` reads the variables **once at import** into class attributes;
`get_config()` picks `dev.py` / `test.py` / `prod.py` from `ENV`. Copy
[`.env.example`](../.env.example) — it lists every variable below.

Two kinds of setting exist:

* **Settings** (this page) — values: URLs, ports, limits. Changing one needs a restart.
* **Feature flags** — on/off switches, evaluated per request, hot-reloadable. See [12](12-feature-flags.md).

At boot the app logs `Config warning: …` for risky production settings (default `SECRET_KEY`,
FAISS in production, no `API_KEYS`, Qdrant selected without `QDRANT_URL`).

## Core

| Var | Default | Notes |
|---|---|---|
| `ENV` | `development` | `development` \| `testing` \| `production` → config class |
| `SECRET_KEY` | dev placeholder | Flask signing key. Set a real one in production |
| `DEBUG` | `false` | Flask debug |
| `PORT` | `5000` | Gunicorn / dev-server port |
| `APP_VERSION`, `GIT_SHA` | `1.1.0` / `unknown` | Set by the Docker build; shown in `/health` and `smartcare_build_info` |
| `MAX_UPLOAD_MB` | `25` | Larger REST bodies → `413` |

## Logging

| Var | Default | Notes |
|---|---|---|
| `LOG_LEVEL` | `INFO` | |
| `LOG_FORMAT` | `text` | `json` = one JSON object per line (Docker image default) |
| `LOG_TO_FILE` | `true` | Rotating file (10 MB × 5). Docker image sets `false` — log to stdout |
| `LOG_FILE` | `logs/app.log` | |

Every line carries a `request_id`. With `LOG_FORMAT=json`, structured extras (`method`, `path`,
`status`, `duration_ms`, `client`) are top-level fields.

## Vector database

| Var | Default | Notes |
|---|---|---|
| `VECTOR_DB_TYPE` | `faiss` (`qdrant` under `ENV=production`) | `faiss` \| `qdrant` |
| `FAISS_INDEX_PATH` | `./faiss_index` | `:memory:` = RAM only (tests) |
| `QDRANT_URL` / `QDRANT_API_KEY` | — | required for `qdrant` |
| `QDRANT_COLLECTION` | `smartcare_products` | recreated if the vector size changes |
| `EMBEDDING_DIM` | `384` | **must match the model** (`intfloat/e5-small` = 384) |

## MSSQL

| Var | Notes |
|---|---|
| `MSSQL_CONNECTION_STRING` | SQLAlchemy URL. Only needed by the sync job. The engine is created lazily, so the web app starts without it |

## Models & inference

| Var | Default | Notes |
|---|---|---|
| `EMBEDDING_MODEL_NAME` | `intfloat/e5-small` | Hugging Face id. Changing it ⇒ rebuild embeddings ([11](11-mlops.md)) |
| `EMBEDDING_MODEL_REVISION` | `main` | **Pin a commit hash in production** |
| `EMBEDDING_BATCH_SIZE` | `32` | micro-batch size for bulk embedding (memory vs. throughput) |
| `TORCH_NUM_THREADS` | `0` (torch default) | Set to your CPU limit in containers |
| `WARM_UP_MODELS` | `true` | Load models at boot (disable only to debug) |
| `YOLO_WEIGHTS` | `models/drug_detector_yolo.pt` | |
| `DDI_CHECKPOINT_PATH` | `models/ddi_mrgnn.pt` | missing ⇒ DDI endpoint answers 503 |
| `DDI_THRESHOLD` | `0.5` | default interaction cut-off |
| `MODEL_REGISTRY_PATH` | `models/registry.yaml` | [11](11-mlops.md) |
| `SEARCH_CACHE_SIZE` / `SEARCH_CACHE_TTL_SECONDS` | `1000` / `300` | in-process search cache |
| `TRANSCRIPTION_PROVIDER` | `api` | `api` (OpenAI Whisper) \| `local` (faster-whisper) |

## External providers

| Var | Used by |
|---|---|
| `OPENAI_API_KEY` | Whisper transcription (`api` provider) — checked when first used, not at import |
| `OPENROUTER_API_KEY` | Chat (OpenRouter) |
| `CHAT_MODEL` (`openai/gpt-5.1-chat`), `CHAT_MAX_TOKENS` (`500`), `CHAT_TIMEOUT_SECONDS` (`30`) | Chat |
| `OCR_API_KEY` | OCR.space (drug-package extraction) |

## Security

| Var | Default | Notes |
|---|---|---|
| `API_KEYS` | empty | `name:key,name2:key2`, `key`, or `name:sha256:<hex>`. Enforced only when flag `api_auth` is on |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_BURST` | `120` / `30` | per client, **per process**; enforced when `rate_limiting` is on |
| `TRUST_PROXY_HEADERS` | `false` | honour `X-Forwarded-For` for the rate-limit identity — only behind a proxy you control |

Details and caveats: [13](13-observability-and-security.md).

## gRPC

| Var | Default | Notes |
|---|---|---|
| `GRPC_PORT` | `50051` | |
| `GRPC_MAX_WORKERS` | `8` | server thread pool |
| `GRPC_MAX_MESSAGE_MB` | `25` | send/receive limit (audio/images travel as `bytes`) |
| `GRPC_ENABLE_REFLECTION` | `true` | lets `grpcurl` work without the `.proto`. Turn off if you don't want the schema discoverable |
| `GRPC_TLS_CERT_FILE` / `GRPC_TLS_KEY_FILE` | — | both set ⇒ TLS; otherwise plaintext (a warning is logged) |
| `GRPC_METRICS_PORT` | `9100` | the gRPC process serves its own `/metrics`; `0` disables |
| `GRPC_SHUTDOWN_GRACE_SECONDS` | `20` | in-flight calls get this long on SIGTERM |

## Sync (MSSQL → vector DB)

| Var | Default | Notes |
|---|---|---|
| `SYNC_SCHEDULER_ENABLED` | `true` | **set `false` on web replicas** and run one `scheduler` instead ([08](08-deployment-and-cicd.md)) |
| `SYNC_RUN_ON_STARTUP` | `true` | one sync ~5 s after boot, on a background thread (never blocks start-up) |
| `SYNC_CRON_HOUR` / `SYNC_CRON_MINUTE` | `2` / `0` | daily run, UTC |

## Gunicorn (all optional)

| Var | Default | What it changes |
|---|---|---|
| `WEB_CONCURRENCY` | `max(2, cpu_count)` | worker processes. Inference is CPU-bound — more workers than cores just compete |
| `GUNICORN_THREADS` | `2` | threads per worker (`gthread`) |
| `GUNICORN_WORKER_CLASS` | `gthread` | |
| `GUNICORN_TIMEOUT` | `120` | too low ⇒ Gunicorn kills workers mid-inference (random 502s) |
| `GUNICORN_GRACEFUL_TIMEOUT` | `30` | |
| `GUNICORN_MAX_REQUESTS` / `_JITTER` | `500` / `50` | recycle workers to bound slow memory growth |
| `GUNICORN_ACCESSLOG` | off | `-` for stdout. The app already logs a structured line per request |
| `GUNICORN_LOG_LEVEL` | `info` | |
| `PROMETHEUS_MULTIPROC_DIR` | `/tmp/prometheus` (Docker) | required for correct `/metrics` with >1 worker; the entrypoint sets and empties it |
