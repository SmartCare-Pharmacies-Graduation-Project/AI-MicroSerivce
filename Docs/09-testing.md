# 09 — Testing

```bash
make test        # pytest (stubs generated first)
make cov         # + coverage report, fails under 88 %
make lint        # ruff (syntax errors, undefined names, unused imports/variables)
```

**266 tests, ~90 % coverage, ~1 minute on one CPU, no network, no real models, no MSSQL.** The same
commands run in CI.

## What's covered (and how)

| Area | File | Approach |
|---|---|---|
| Feature flags | `test_feature_flags.py` | env, file overrides, hot reload, malformed file, sticky percentage rollout |
| Auth, rate limiter | `test_security.py` | plain / named / hashed keys; token bucket with an injected fake clock |
| REST pipeline | `test_rest_pipeline.py` | real Flask app: 401/429/413, request ids, error shapes, metrics labels |
| Health & ops | `test_health_ops.py` | live/ready/models/features/sync endpoints |
| **gRPC** | `test_grpc_api.py` | a **real server on a local socket + real client**: every RPC, validation, status mapping, auth, rate limit, health, reflection, TLS (self-signed cert via `openssl`) |
| Embeddings | `test_embeddings.py` | a **tiny real BERT** built locally: shapes, normalisation, order preservation, micro-batching equivalence, int8 quantization, caching |
| DDI model | `test_ddi_model.py` | a real random-weight MR-GNN checkpoint + RDKit: single/batch/invalid SMILES/checkpoint formats |
| Vector stores | `test_faiss_repo.py`, `test_qdrant_repo.py` | **real FAISS** in a temp dir (upsert, persistence, ids); Qdrant client mocked |
| MSSQL layer | `test_mssql_repos.py` | sync-state repo on in-memory SQLite; product repo with a mocked session; lazy engine |
| Sync | `test_sync.py` | fakes for repos/embedder: watermark rules, batching, single-flight runner, scheduler, CLI exit codes |
| MLOps | `test_registry_and_mlops.py` | registry statuses, **the shipped manifest matches the files in the repo**, evaluation metrics, golden-set sanity |
| Services & misc | `test_*_service.py`, `test_misc_units.py`, `test_semantic_extras_and_scripts.py` | cache/flags/metrics, warm-up, Whisper, logging, config, scripts (as subprocesses) |

Regression tests exist for most bugs fixed in this round (FAISS duplicate upserts, misaligned sync batches,
watermark advancing on failure, voice-search dict crash, 413→500, YAML numeric-hash pin, import-time crashes, …) —
grep for "Regression" in `App/tests`. The invalid `cd.yml` was verified with `actionlint`, not pytest.

## Writing tests here

* `conftest.py` has an autouse fixture that resets flags, env vars, caches, service singletons and readiness
  between tests — **you don't need to clean up after yourself**, and flags are changed with
  `monkeypatch.setenv("FEATURE_X", "false")`.
* `make_app(**config_overrides)` (in `conftest.py`) builds an app from `TestConfig` with overrides:
  `make_app(API_KEYS=["web:k"], RATE_LIMIT_BURST=2)`.
* Mock a service where the **route** looks it up: `patch("App.api.v1.routes.semantic_search.get_semantic_search_service", ...)`.
  For gRPC the servicer resolves services at call time, so `monkeypatch.setattr(providers, "get_chat_service", ...)` works.
* Need an embedding model? Use `App/tests/helpers.py::build_tiny_encoder` rather than downloading anything.
* Mock the vector DB with `MagicMock` for service tests, but test repositories against the real thing
  (FAISS, SQLite) where you can.
* Tests must not need network, API keys, a GPU or MSSQL. If you must touch one, mock it.

## What is *not* tested here (be honest about it)

* **Real model quality.** Tests use random-weight models; they prove plumbing, not accuracy. Quality is the job of the
  ML quality gate ([11](11-mlops.md)) which needs Hugging Face access.
* **Docker/compose.** The Dockerfile, compose file and the CD publish step are exercised by CI's `docker-smoke` job and a
  real tag push, not by pytest.
* **A real MSSQL / Qdrant server.** Repositories are tested against SQLite / mocks; add an integration job with service
  containers if these become a source of bugs.
* **Load behaviour.** Use `scripts/loadtest.py` or k6 against a running instance.
