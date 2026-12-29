# 08 — Deployment & CI/CD

## The image

One multi-stage `Dockerfile` produces one image that plays several roles, chosen by `SERVICE_MODE`
(handled by `docker/entrypoint.sh`):

| `SERVICE_MODE` | Runs | Probe used by `HEALTHCHECK` |
|---|---|---|
| `rest` (default) | Gunicorn → Flask, `:5000` | `GET /api/v1/health/ready` |
| `grpc` | gRPC server `:50051`, metrics `:9100` | `grpc.health.v1` (`scripts/grpc_healthcheck.py`) |
| `scheduler` | daily MSSQL→vector sync loop | — |
| `sync [--full]` | one-shot sync, exits | — |
| `rebuild` | one-shot full re-embedding, exits | — |
| anything else | executed as a command (`docker run IMG python -m pytest`) | — |

Build details that matter:

* **CPU-only PyTorch** from the PyTorch index (PyPI's wheel adds ~3 GB of CUDA libraries).
* **Dependency layer is cached** separately from code, so a code change doesn't reinstall PyTorch.
* **gRPC stubs are generated inside the build** (`grpcio-tools` is installed, used, and uninstalled).
* **The embedding model is baked into the image** (`BAKE_MODELS=true`, default). Containers start
  offline and fast, and `HF_HUB_OFFLINE=1` is set automatically so nothing is fetched at runtime.
  Use `--build-arg BAKE_MODELS=false` for quick dev/CI builds (the model then downloads on first start).
* **Base image pinned to `bookworm`** — the Microsoft ODBC apt repo in the file is Debian 12's.
* Runs as a **non-root** user; logs go to stdout as JSON; `/tmp/prometheus` holds multiprocess metrics.
* Build args: `APP_VERSION`, `GIT_SHA` (shown in `/health` and `smartcare_build_info`),
  `EMBEDDING_MODEL_NAME`, `EMBEDDING_MODEL_REVISION`.

```bash
docker build -t smartcare-ai:local .
docker run --rm -p 5000:5000 --env-file .env smartcare-ai:local                          # REST
docker run --rm -p 50051:50051 -p 9100:9100 --env-file .env -e SERVICE_MODE=grpc smartcare-ai:local
docker run --rm --env-file .env -e SERVICE_MODE=sync smartcare-ai:local --full           # one-off full sync
```

## Recommended production topology

```
            ┌──────────────┐       ┌───────────────┐
 .NET ────► │ rest  × N    │ ────► │               │
 backend    │ grpc  × N    │ ────► │   Qdrant      │ ◄──── scheduler × 1   ◄── MSSQL
            └──────────────┘       │ (persistent)  │       (SERVICE_MODE=scheduler)
                  │                └───────────────┘
                  └──► Prometheus scrapes rest:5000/metrics and grpc:9100/metrics
```

* **Vector DB = Qdrant.** FAISS is per-process local state; replicas wouldn't see each other's (or
  the scheduler's) writes.
* **Exactly one scheduler.** Set `SYNC_SCHEDULER_ENABLED=false` on `rest`/`grpc` replicas.
* **Scale `rest` and `grpc` independently.** They are separate deployments of the same image; each
  loads its own copy of the models (~hundreds of MB), so size memory per replica accordingly.
* **Probes:** liveness `/api/v1/health/live`, readiness `/api/v1/health/ready` (REST); for gRPC use
  the standard health protocol (Kubernetes ≥1.24 has a native `grpc:` probe).
* **Secrets** (`API_KEYS`, `OPENAI_API_KEY`, `QDRANT_API_KEY`, `MSSQL_CONNECTION_STRING`) via your
  platform's secret store, not baked into images or committed `.env` files.
* **Feature-flag file:** mount a ConfigMap/volume and set `FEATURE_FLAGS_FILE` to flip flags with no
  restart ([12](12-feature-flags.md)).
* **Terminate TLS** at your ingress/mesh, or set `GRPC_TLS_CERT_FILE/KEY_FILE` for gRPC.

`docker-compose.yml` models this on one host (`docker compose up`, `--profile sync`,
`--profile observability`).

## Gunicorn tuning (REST)

`gunicorn_conf.py`, all overridable with env vars ([03](03-configuration.md#gunicorn-all-optional)):

* `preload_app = True` — models load once in the master, workers share them copy-on-write.
* `workers ≈ cores` (not the I/O-bound `2N+1`): inference is CPU-bound.
* `timeout = 120`: Gunicorn's default 30 s kills a worker mid-inference → random 502s.
* `max_requests` + jitter recycle workers to bound memory growth.
* `/dev/shm` worker tmp dir avoids false "worker timeout" in containers.
* `child_exit` hook cleans Prometheus multiprocess files.

Start-up no longer waits for the sync (it used to run it synchronously in `on_starting`, so the
server wouldn't bind until MSSQL finished — or at all if MSSQL was unreachable).

## CI — `.github/workflows/ci.yml`

Runs on every push/PR to `main`/`develop` and is reused by CD.

| Job | Steps |
|---|---|
| **test** | install CPU torch + `requirements-dev.txt` → generate gRPC stubs → `ruff` → `verify_models.py` (hash check) → `pytest` with the coverage gate → upload `coverage.xml`/`junit.xml` |
| **docker-smoke** | build the image → start it in `rest` mode and check `/health/live`, `/health`, `/health/ready`, `/metrics`, `/models?verify=true` → start `grpc` mode and check it reports `SERVING` |

## CD — `.github/workflows/cd.yml` (Docker Hub)

| Trigger | Result |
|---|---|
| push to `main` | CI → build (models baked) → Trivy scan → push `<repo>:main` and `<repo>:sha-<short>` |
| tag `vX.Y.Z` | the above **plus** `:X.Y.Z`, `:X.Y`, `:latest`, a GitHub Release with generated notes, and the optional deploy webhook (behind the `production` environment, where you can require approvals) |
| manual (`workflow_dispatch`) | same as a branch push |

**Setup (once)**

1. Docker Hub → Account Settings → Security → *New Access Token* (Read & Write).
2. GitHub repo → Settings → Secrets and variables → Actions:
   * secrets `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`
   * (optional) variable `DOCKERHUB_REPOSITORY` if the image isn't `<username>/smartcare-ai`
   * (optional) secret `AZURE_WEBHOOK_URL` to trigger a redeploy
3. Settings → Environments → `production` → add *Required reviewers* for a manual approval gate.
4. Release: `git tag v1.2.0 && git push origin v1.2.0`.

CD fails fast with a clear message if `DOCKERHUB_USERNAME` is missing. The Trivy step blocks the push on
**fixable CRITICAL** vulnerabilities; relax it (`severity`, `exit-code`) if it proves too noisy.

> **Fixed from the previous pipeline:** `cd.yml` used `if: ${{ secrets.AZURE_WEBHOOK_URL != '' }}`, which
> GitHub rejects (the `secrets` context isn't available in step conditions), and `.gitignore` listed
> `cd.yml`/`ci.yml`, so the workflows were git-ignored. Both fixed; `actionlint` passes on all workflows.

## ML quality gate — `.github/workflows/ml-quality.yml`

Runs when model files, the registry, or the golden set change (and on demand). Needs Hugging Face access, so
it is separate from fast CI: `verify_models.py --strict` then `evaluate_intent.py` against thresholds. See
[11 — MLOps](11-mlops.md).

## Dependabot

Weekly PRs for pip, Docker base image and GitHub Actions (`.github/dependabot.yml`). Because model-adjacent
pins (`scikit-learn`, `numpy`, `torch`, `transformers`) can silently change numerical behaviour, review those PRs
with the ML quality gate green, not just CI.

## Rolling back

Images are immutable and tagged by version and commit: redeploy the previous `:X.Y.Z` or `:sha-…`. Because the
vector DB is derived data and the schema is additive, a rollback does not need a data migration — unless the
rolled-back version used a different embedding model, in which case run `rebuild` after rolling back.
