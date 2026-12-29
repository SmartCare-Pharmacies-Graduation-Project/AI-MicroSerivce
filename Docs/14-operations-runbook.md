# 14 — Operations runbook

Quick answers for "it's broken". Start with `GET /api/v1/health/ready`, `GET /api/v1/models?verify=true`,
`GET /api/v1/features`, and the logs filtered by `request_id` / `error_id`.

| Symptom | Likely cause | Check / fix |
|---|---|---|
| Container never becomes healthy | models still loading (first start without baked model downloads ~130 MB) or warm-up failed | logs for `Warming up…` / `Model warm-up failed`; `/health/ready` shows which check; ensure the image was built with `BAKE_MODELS=true` |
| `/health/ready` 503, `vector_db` not ok | Qdrant down/unreachable/URL wrong | `QDRANT_URL`, network, Qdrant logs. Service self-heals once it answers |
| `/health/ready` 503, `model_warm_up` | warm-up exception | logs show the traceback; common: Hub unreachable with an unbaked image, bad `EMBEDDING_MODEL_NAME`, OOM |
| Boot fails: `ModelIntegrityError` | `model_checksum_verification` on and a file's hash differs | `scripts/verify_models.py`; if the change is intended, re-pin the hash (see [11](11-mlops.md)) |
| Searches return nothing | vector DB empty or stale | `smartcare_sync_last_success_timestamp_seconds`; run `SERVICE_MODE=sync`; check scheduler logs |
| Search results duplicated | an old FAISS index from before the upsert fix | rebuild: delete `faiss_index/`, `python -m Jobs.rebuild_embeddings` |
| Results look "off" after a model change | vectors from the old embedding model | `python -m Jobs.rebuild_embeddings` |
| Lots of `400 … medical purposes` | intent gate rejecting real queries | `smartcare_intent_decisions_total`; evaluate classifier ([11](11-mlops.md)); the golden set shows which |
| `401` everywhere | `api_auth` on and client has no/wrong key, or `API_KEYS` empty (fail-closed) | `GET /features` shows the flag source; fix the client key / config |
| `429` | rate limit | `Retry-After`; raise `RATE_LIMIT_*` or fix the client; limit is per process |
| `503 Feature disabled` | a flag is off | `GET /features`; remove the override in the flag file / env |
| `503` on `/contradictions/check` | no DDI checkpoint | expected until `models/ddi_mrgnn.pt` exists |
| `500` with `error_id` | unexpected exception | grep logs for the id → full traceback |
| Chat/voice 500: `OPENAI_API_KEY is not set` | missing key (only that feature fails) | set the key, or disable the flag |
| Random 502s under load | worker killed mid-request | raise `GUNICORN_TIMEOUT`; check memory (OOM-killer); reduce `WEB_CONCURRENCY` |
| Memory growth | PyTorch/allocator fragmentation | `GUNICORN_MAX_REQUESTS` recycling is on; lower it; confirm one scheduler, not N embedded ones |
| Sync "complete: false" / exit 2 | some products failed (e.g. embedding error) | logs list them; **watermark not advanced**, next run retries; fix cause and re-run |
| Sync runs N times a day | embedded scheduler on every replica | `SYNC_SCHEDULER_ENABLED=false` on web replicas; run one `scheduler` |
| gRPC `UNAVAILABLE` for every call | server NOT_SERVING (warming up / shutting down), or `grpc_api` off | `grpc.health.v1` check; logs |
| gRPC `RESOURCE_EXHAUSTED: message larger…` | payload over `GRPC_MAX_MESSAGE_MB` | raise on both sides |
| `/metrics` shows only one worker's numbers | `PROMETHEUS_MULTIPROC_DIR` not set before Gunicorn started | use the image entrypoint, or export it before launching |

## Routine tasks

```bash
# full re-embed (after changing embedding model / text template)
docker run --rm --env-file .env -e SERVICE_MODE=rebuild IMAGE

# one-off incremental sync
docker run --rm --env-file .env -e SERVICE_MODE=sync IMAGE

# kill-switch a feature right now (flag file mounted), no restart
jq '.chat=false' flags.json > flags.tmp && mv flags.tmp flags.json     # atomic replace

# roll back
# redeploy the previous image tag (:X.Y.Z or :sha-<short>); rebuild embeddings only if the embedding model differed
```

## Capacity notes

* Each REST/gRPC replica holds its own copy of the models (hundreds of MB). Scale replicas for throughput, but budget memory.
* Inference is CPU-bound: ~1 worker per core; set `TORCH_NUM_THREADS` to the container CPU limit.
* The in-process caches are per worker; they reduce load but are not shared.
