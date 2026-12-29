# 07 — Data Layer

## MSSQL — the system of record

`App/models/product.py` (SQLAlchemy) + `App/repositories/mssql/` +
`App/schemas/drug.py` (the Pydantic shape returned to callers).

Products carry the usual catalog fields (name, price, category, active
ingredients, contraindications, ...) plus `Smiles` — a nullable column
added for the DDI model (see
[06 — ML Models](06-ml-models.md#drug-drug-interaction-ddi-model)).
Nullable because existing rows need backfilling; a product with no SMILES
just can't be scored by the GNN yet.

Migrations live in `alembic/versions/`. Run with:
```bash
alembic upgrade head
```

## Vector database — derived, rebuildable

`App/repositories/vector/` — `VectorRepository` (`base.py`) is the
interface; `faiss_repo.py` (local file-backed index, for dev) and
`qdrant_repo.py` (for prod) both implement it. Which one is active is a
single config value (`VECTOR_DB_TYPE`), resolved by
`repository_factory.py`, which now returns **one shared instance per process** and imports the
backend lazily (a Qdrant deployment never imports `faiss`).

Behaviour worth knowing:

* **Upsert is a real upsert.** FAISS' `add_with_ids()` only appends, so re-syncing a changed
  product used to leave a stale duplicate and return the product twice; `add()` now removes the
  id first.
* **Atomic persistence.** The FAISS index/metadata files are written to a temp file and renamed.
* **Ids.** UUID/hex ids keep their original numeric mapping (existing indexes stay valid); other
  strings map through SHA-256 instead of raising.
* **FAISS is per-process local state** — not shared between replicas or with the scheduler
  process. Use Qdrant for anything beyond a single process. `ping()` backs `/health/ready`.

Both implementations expose the same read surface beyond plain vector
search:
- `get_product_text(product_id)` — for display/debugging
- `get_product_smiles(product_id)` — used by `ContradictionService`
- `get_vector(product_id)` — the stored embedding itself, used by
  `SimilarityService`

The vector DB holds nothing that isn't derivable from MSSQL — delete it and
`Jobs/sync_products.py` can rebuild it from scratch.

## Keeping the vector DB in sync

`App/services/Sync_vector_Db/sync_db_service.py` + `Jobs/sync_products.py`. For each product changed
since the last run: build the searchable text, embed it in micro-batches, and upsert vector +
metadata (`product_id`, `category_id`, `price`, `dosage_form`, ratings, timestamps, `smiles`…).
Unavailable/deleted products are removed in one batched delete.

**Watermark.** `sync_state_repo` stores the last successful sync time. Two fixes versus the first
version: (1) the watermark only advances if *every* product succeeded — before, a failed
embedding batch still advanced it, so those products were never retried; (2) it is the time the
run *started*, so a row edited mid-run is picked up next time instead of missed. The run result
includes `complete`, `skipped` and `duration_seconds`.

**Ways to run it**

| How | When |
|---|---|
| `python -m Jobs.sync_products` | one-shot incremental (cron / Kubernetes CronJob / CI). Exit 0 ok · 2 finished with skipped products · 1 failed |
| `python -m Jobs.sync_products --full` or `python -m Jobs.rebuild_embeddings` | re-embed everything (after an embedding-model or text-template change) |
| `python -m Jobs.sync_products --scheduler`  (`SERVICE_MODE=scheduler`) | **recommended in production**: one dedicated process, daily at `SYNC_CRON_*` UTC + once at start |
| embedded scheduler in the web process (`SYNC_SCHEDULER_ENABLED=true`, legacy default) | single-container setups. The first sync runs on a background thread and no longer blocks start-up |
| `POST /api/v1/sync` (flag `manual_sync`) | ad-hoc trigger |

Why a dedicated scheduler: with N web replicas the embedded scheduler runs N syncs, and a heavy
PyTorch job inside Gunicorn's master competes with the master's job of forking replacement
workers. Set `SYNC_SCHEDULER_ENABLED=false` on web replicas.

Monitoring: `smartcare_sync_runs_total{result}`, `smartcare_sync_items_total{outcome}`,
`smartcare_sync_last_success_timestamp_seconds` (alert `SmartCareSyncStale`).

## The cache

`App/repositories/cache.py` — a small in-process TTL + LRU cache
(`TTLCache`), no external dependency, sized by `SEARCH_CACHE_SIZE` / `SEARCH_CACHE_TTL_SECONDS`.
`SemanticSearchService` uses it to skip embedding + intent classification + vector search for
repeated identical queries within the TTL window (switch off with the `response_cache` flag), and
`EmbeddingService` caches single-query embeddings.

It's process-local: each Gunicorn worker has its own cache, which is fine
for a single-node deployment (still eliminates repeat inference within a
worker's lifetime) but won't be shared across workers or multiple
instances. If this ever needs to be shared, swap `TTLCache` for a
Redis-backed implementation behind the same `get`/`set` interface — nothing
else has to change.
