# AGENTS.md — read this first

SmartCare-AI: the **AI microservice** of an online pharmacy. It serves medical semantic search, similar-drug lookup,
GNN drug-drug-interaction checks, voice search, LLM chat and package-photo extraction to a .NET backend, over **REST
(Flask)** and **gRPC**. Python 3.11. Advisory only — it never makes medical decisions.

Deeper context: [`.agents/README.md`](.agents/README.md) (index) · human docs: [`Docs/`](Docs/README.md).

## Architecture in 8 lines
```
REST (App/api)  ┐  request pipeline: request-id → API-key auth → rate limit → feature flag → Pydantic validation
gRPC (App/grpc_api) ┘                         │ (same authenticator/limiter/flags/metrics on both)
                                              ▼
              Services  App/services/*   ← ALL business logic; resolved via App/services/service_providers.py (lazy, cached)
                                              ▼
   Repositories App/repositories/* (vector DB: FAISS|Qdrant, MSSQL)   ML models App/ML/ai_models/*   External APIs
```
One Docker image, several roles via `SERVICE_MODE`: `rest` | `grpc` | `scheduler` | `sync` | `rebuild`.

## Commands
```bash
make proto        # generate gRPC stubs (git-ignored, derived from proto/)   — needed before tests on a fresh clone
make test         # 266 tests, offline, ~1 min        make cov  # + 88 % coverage gate        make lint  # ruff
python scripts/verify_models.py        # model files vs models/registry.yaml hashes
python scripts/gen_repo_map.py         # refresh .agents/context/repo-map.md (CI checks it)
make run / make run-grpc / docker compose up --build
```
Install: CPU torch first (`pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu`) then `pip install -r requirements.txt`.

## Rules that will save you time
1. **Business logic goes in `App/services/`, never in routes or the gRPC servicer.** Those are thin adapters.
2. **Keep imports lazy.** Don't import torch/ultralytics/faster-whisper/openai at module top in code reachable from
   `App/__init__.py`, `service_providers.py` or `App/config`. Concrete services are imported *inside* the getters.
3. **Never read a flag at import time.** Use `FeatureFlags.is_enabled("name")` at call time (flags are hot-reloadable).
   New flag → `FLAG_DEFINITIONS` + `.env.example` + `Docs/12-feature-flags.md` + a test.
4. **REST and gRPC must stay in sync.** New capability = route + `.proto` RPC + servicer method + tests for both + docs.
   Never renumber/reuse proto field numbers.
5. **No raw exception text to clients.** Raise `SmartCareException` subclasses (`App/utils/exceptions.py`); unexpected errors go
   through `internal_error_response()`.
6. **Tests must be offline** (no network, keys, GPU, MSSQL). Use the autouse fixtures in `App/tests/conftest.py`,
   `make_app(**overrides)`, and `App/tests/helpers.py::build_tiny_encoder`. Every bug fix gets a `Regression` test.
7. **Model files are hash-pinned** in `models/registry.yaml`. Change a model ⇒ re-pin; embedding model/template change ⇒
   `python -m Jobs.rebuild_embeddings`. Quote hashes in YAML.
8. **Config:** new setting → `App/config/base.py` + `.env.example` + `Docs/03-configuration.md`.
9. Don't commit `App/grpc_api/generated/`, `.env`, `faiss_index/`, `logs/`.
10. Update `Docs/` and `.agents/` when behaviour changes. `repo-map.md` is generated from module docstrings — give new files one.

## Gotchas (the expensive ones)
* FAISS is per-process local state; production must use Qdrant. In-process cache and rate limiter are **per worker**.
* Semantic search returns a **dict** `{"success": False, ...}` (not a list) for non-medical queries; callers must handle it.
* `Prometheus` multiprocess needs `PROMETHEUS_MULTIPROC_DIR` set *before* gunicorn starts (the entrypoint does it).
* `intent_model.pkl` was trained on scikit-learn 1.8.0 but 1.4.2 is pinned (works, warns).
* Web replicas must set `SYNC_SCHEDULER_ENABLED=false`; run exactly one `scheduler`.
* More in [`.agents/context/04-gotchas.md`](.agents/context/04-gotchas.md).

## Where to look
| I need to… | Go to |
|---|---|
| find a file | `.agents/context/repo-map.md` |
| add an endpoint / RPC / flag / setting / model | `.agents/playbooks/` |
| know a term (DDI, SMILES, watermark…) | `.agents/context/glossary.md` |
| understand conventions & pitfalls | `.agents/context/03-conventions.md`, `04-gotchas.md` |
