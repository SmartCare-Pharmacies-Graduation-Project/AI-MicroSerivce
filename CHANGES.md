# Changelog

## 1.1.0 — Production hardening: gRPC, MLOps, flags, observability, CI/CD

Highlights: a gRPC microservice API, hot-reloadable feature flags, a model registry with integrity checks, Prometheus
metrics, API-key auth + rate limiting, a Docker Hub CI/CD pipeline, a 266-test offline suite (~90 % coverage), full docs and an
AI-agent context pack. Details by theme below; **bugs found and fixed along the way** are listed first because they
affected correctness or deployability.

### Bugs fixed (most have a regression test; the rest were verified with actionlint or a live run)
- **App could not be imported without `OPENAI_API_KEY`** (module-level `raise` in `WhisperAPI`), so `pytest` failed at collection
  in CI and the service could not boot with voice/chat unused. Key is now checked when the service is constructed; imports are lazy.
- **Docker image would crash on import**: `faiss-cpu` was commented out of `requirements-prod.txt` while the vector factory imported FAISS
  unconditionally. Backends are now imported lazily and `faiss-cpu` is pinned.
- **`cd.yml` was invalid** (`secrets` in a step `if:`) and `.gitignore` listed `ci.yml`/`cd.yml`. Both fixed; `actionlint` passes.
- **Gunicorn blocked on a full sync before binding its port** and crashed at import if `MSSQL_CONNECTION_STRING` was unset
  (engine created at import). Sync now runs on a background thread; engine is lazy.
- **FAISS `add()` appended instead of upserting** → duplicate hits after every re-sync.
- **Sync watermark advanced even when embedding batches failed** → those products were never retried; it also used run-*end* time,
  missing rows edited mid-run. Fixed (advance only on full success; use run-start time).
- **Sync list misalignment**: text/id were appended before metadata was built, pairing metadata with the wrong ids if one product failed.
- **Voice search crashed on non-medical speech** (dict treated as a list) and **hid provider outages as empty results**.
- **Oversized uploads returned 500** instead of 413.
- **`ProdConfig.SECRET_KEY` was a `@property`**, which Flask reads off the class as a property object — the guard never ran.
- **The embedding model was loaded once per consumer** (search, voice, sync) instead of once per process; same for vector clients.
- YAML parsed an all-digit hash as an integer (silently disabling the integrity check); `python wsgi.py` did nothing; `requirements.txt` pinned a different
  dependency set than production; `opencv-python` 5.x conflicted with the numpy pin.

### New
- **gRPC** (`proto/…/smartcare.proto`, `App/grpc_api/`): 7 RPCs mirroring REST, `grpc.health.v1`, reflection, optional TLS, auth/rate-limit/request-id interceptor,
  graceful shutdown, Prometheus on :9100. Same service layer as REST.
- **Feature flags**: evaluated per call; env → JSON file (hot reload) → default; sticky percentage rollouts; `/features` + `GetFeatureFlags`; 14 flags incl. operational ones.
- **MLOps**: `models/registry.yaml` + `App/mlops/registry.py` (SHA-256 pins, `/models?verify=true`, boot check flag), intent evaluation gate + golden set,
  int8 quantization option, micro-batching, query-embedding cache, benchmark/loadtest scripts, drift metrics and Prometheus alert rules, `Jobs.rebuild_embeddings`.
- **Observability/security**: JSON logs with request ids (configured once), Prometheus metrics (multi-worker aware), `/health/live` + `/health/ready`,
  API-key auth (hashed keys), token-bucket rate limiting, upload cap, security headers, startup config warnings.
- **Deployment**: multi-stage Dockerfile with `SERVICE_MODE` (rest/grpc/scheduler/sync/rebuild), baked models, non-root, mode-aware healthcheck;
  `docker-compose.yml` (+ sync and observability profiles); Makefile.
- **CI/CD**: `ci.yml` (lint, tests+coverage gate, image smoke tests), `cd.yml` (Docker Hub semver/sha tags, Trivy, GitHub Release, deploy hook),
  `ml-quality.yml`, Dependabot, PR template.
- **Tests**: 30 → 266, offline; real FAISS / real gRPC server / tiny real BERT / real MR-GNN checkpoint; coverage gate 88 %.
- **Docs**: all pages updated; new pages 10–14; `AGENTS.md`, `CLAUDE.md`, `.agents/` (context, playbooks, generated repo map).

### Behaviour changes to be aware of
- `SYNC_SCHEDULER_ENABLED` still defaults to `true` (unchanged), but the first sync is now asynchronous. In production run one `scheduler` and set it `false` on web replicas.
- `POST /api/v1/sync` now really triggers a sync, but only when the `manual_sync` flag is on (default off).
- `requirements.txt` now includes `requirements-dev.txt` → `requirements-prod.txt` (it used to be a separate, conflicting freeze). `pandas` was dropped (unused).
- Auth and rate limiting exist but are **off by default** (flags `api_auth`, `rate_limiting`) so nothing breaks on upgrade. Turn them on.
- Removed empty stubs `App/utils/helpers.py`, `App/utils/metrics.py`, `Jobs/cleanup_vectors.py`.

### Known limitations / not done
- Real-model quality and quantization speed-ups were **not measurable** in the build environment (no Hugging Face access): thresholds in `ml-quality.yml` are placeholders to calibrate; no speed-up is claimed.
- Docker image build and the CD publish step were **not executed** here (no Docker daemon); the Dockerfile's pieces were exercised individually (entrypoint under real Gunicorn/gRPC, stub generation, lint), and CI's `docker-smoke` job is the first full build.
- `intent_model.pkl` was trained with scikit-learn 1.8.0; 1.4.2 is pinned (loads and predicts, with a warning).
- Rate limiter and caches are per process. No ONNX export, Redis, or experiment tracking.

---

## 1.0.x — Production-Readiness Changes

Scope: code quality, model-response latency, and request handling, ahead of a
production deploy. This is not a full rewrite — it targets the highest-impact
issues found in the existing codebase.

## Performance

- **Fixed duplicate model inference in semantic search.**
  `SemanticSearchService.search()` previously called the embedding model
  *twice* per request — once inside `is_medical_query()` for intent
  classification, and again for the actual vector search. `is_medical_query`
  now takes the already-computed embedding instead of raw text, cutting
  embedding-model calls per request in half.

- **Eliminated per-worker cold-start latency.** The embedding model was
  lazy-loaded — nothing triggered `get_semantic_search_service()` until the
  first real request hit a given Gunicorn worker, so that request (after
  every deploy, restart, or worker recycle) paid the full multi-second model
  -load cost. `App/__init__.py` now warms the model up during `create_app()`
  (skipped in `TESTING`). Combined with `preload_app = True` in
  `gunicorn_conf.py`, this means the model loads exactly once in the master
  process before fork, and every worker shares it via copy-on-write instead
  of loading its own copy or paying a cold first request.

- **Implemented the query cache that was stubbed out.**
  `App/repositories/cache.py` was a 0-byte empty file. It now contains a
  small thread-safe TTL/LRU cache, wired into `SemanticSearchService.search()`
  so repeated identical queries skip embedding + intent classification +
  vector search entirely.

- **Tuned Gunicorn for a CPU-bound ML workload** (`gunicorn_conf.py`):
  - `preload_app = True` — loads the embedding model once in the master
    process before forking, so workers share it via copy-on-write instead of
    each worker loading its own full copy (previously 4 workers = ~4x model
    memory).
  - `timeout` raised from Gunicorn's 30s default to 120s (configurable) so
    slower embedding/transcription/LLM calls aren't killed mid-request.
  - `workers`/`threads` follow a CPU-bound heuristic instead of the I/O-bound
    `2N+1` rule, and are overridable via `WEB_CONCURRENCY` / `GUNICORN_*` env
    vars per deployment target.
  - `max_requests` + jitter recycle workers periodically to bound slow
    memory growth from long-lived model/tokenizer state.
  - Removed the conflicting hardcoded `-w 4 -b 0.0.0.0:5000` in the
    Dockerfile's `CMD`, which was silently overriding the config file.

## Request handling / robustness

- **Stopped leaking internal exception text to API clients.** All six route
  handlers returned `str(e)` directly in the JSON error body on unexpected
  failures — this can expose file paths, SQL, connection details, or library
  internals. Added `internal_error_response()` in `App/utils/exceptions.py`:
  logs the full exception server-side with a short correlation id, and
  returns only a generic message + that id to the client.
- **Added exponential backoff to `ChatService`'s retry loop** — it retried
  the upstream LLM call up to 3 times with zero delay, which just re-hits a
  transient failure (e.g. rate limit) immediately.
- **`/chat` JSON body handling hardened** — `request.get_json()` could raise
  or pass `None` into the Pydantic model if the client sent a malformed or
  empty JSON body; now uses `get_json(silent=True)` with an explicit check.

## Code quality

- Removed duplicate imports in `App/api/v1/routes/chat.py`.
- Fixed a test-suite bug in `test_semantic_search_service.py`: the mocks
  patched `embed_texts` (plural), but the service calls `embed_text`
  (singular), so every test was silently exercising `MagicMock()`'s default
  `len() == 0` short-circuit instead of the real code path.
- Renamed the stray `best (1).pt` model file (space + parens in a filename)
  to `models/drug_detector_yolo.pt`, referenced via `YOLO_WEIGHTS` env var
  with a sane default in `App/config/base.py`.
- Added `.env.example` — the README already instructed `cp .env.example
  .env`, but the file didn't exist.

## Suggested follow-ups (not done here — flagging for visibility)

- Consider Git LFS for `models/` binaries (YOLO + DDI checkpoints).
- No `LICENSE` file — add one once the licensing model is decided.
- If this scales beyond a single node, the in-process cache won't be shared
  across workers/instances; swap `TTLCache` for Redis behind the same
  `get`/`set` interface at that point.
- `Products.Smiles` is nullable and unbackfilled for existing rows — the
  DDI feature only scores pairs where both products have a SMILES value.
  Backfilling is a data task, not a code change.

## GNN drug-interaction integration (this round)

- Replaced the old ContradictionService (text-embedding similarity +
  hardcoded "opposite effect" keyword pairs) with an MR-GNN model
  (`App/ML/ai_models/DDI`) that reasons about actual molecular structure.
- Added the `Smiles` column + migration, wired it through the sync job and
  both vector-repo implementations (`get_product_smiles`).
- Fixed a real bug along the way: `similarity_threshold` was accepted by
  the `/contradictions/check` request schema but never actually passed to
  the service — the parameter was dead. Renamed to `probability_threshold`
  and now wired through correctly.
- Batches all candidates into a single GNN forward pass per request
  instead of one model call per candidate.
- `ModelUnavailableError` (503) if the checkpoint isn't loaded, instead of
  a crash — see `models/README.md` for where to place it.
- Updated `Dockerfile`/requirements for `torch-geometric` + `rdkit`; added
  CI (`ci.yml`: test + Docker build validation) and CD (`cd.yml`: push to
  Docker Hub, trigger Azure) workflows.
- Restructured `Docs/` into a numbered, accurate reference (old aspirational
  docs moved to `Docs/legacy/`) and rewrote the root README.

