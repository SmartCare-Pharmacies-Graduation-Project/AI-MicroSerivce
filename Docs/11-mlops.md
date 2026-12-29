# 11 — MLOps & Performance

"MLOps" here means: **know exactly which model is running, prove it hasn't been tampered with, make it fast,
measure its quality, notice when it degrades, and change it safely.** This page maps each of those to what is in
the repo — and says plainly what is *not* automated yet.

```
 change a model ──► registry.yaml (version + sha256) ──► CI: verify hashes ──► ML gate: evaluate on golden set
                                                                     │
 build image (model baked in, pinned revision) ◄─────────────────────┘
        │
        ▼
 boot: optional integrity check ─► warm-up ─► /health/ready ─► serve ─► Prometheus: quality + latency signals ─► alerts
        │
        └─ embedding model changed? ─► python -m Jobs.rebuild_embeddings
```

## 1. Model registry — `models/registry.yaml`

Single manifest of every model the service loads: `kind`, `version`, and either a file `path` + pinned `sha256`, or a Hub
`source` + `revision`.

| Model | Pinned by | Notes |
|---|---|---|
| `embedding` (`intfloat/e5-small`) | Hub `revision` | currently `main` — **pin a commit hash** (copy it from the model page) |
| `intent_classifier` | sha256 | scikit-learn pickle |
| `drug_detector` (YOLO) | sha256 | |
| `ddi` (MR-GNN) | sha256 (`null` until a checkpoint is released) | optional; absent ⇒ 503 on that endpoint |

Why hashes: the intent model is a **pickle** (loading executes code) and the others are PyTorch checkpoints. A pinned hash
means "the file loaded in production is the one that was reviewed in the PR".

```bash
python scripts/verify_models.py                 # report; exit 1 on mismatch / missing required file
python scripts/verify_models.py --strict        # also fail on files with no hash yet
python scripts/verify_models.py --print-hashes  # show current hashes (to pin a new file)
curl 'localhost:5000/api/v1/models?verify=true' # same, from the running service
```

Enforcement points: CI (`verify_models.py`), a unit test that the shipped manifest matches the repo's files (so replacing a
model without re-pinning fails the build), and — opt-in — **boot-time**: enable the `model_checksum_verification` flag and the
service logs/raises on a mismatch before loading anything, and `get_intent_model()` verifies before unpickling.

> YAML gotcha, now handled: an unquoted hash made only of digits is parsed as an integer and would silently disable the
> check. The loader coerces it back to text and a regression test covers it. Quote hashes anyway.

### Changing a model (the procedure)

1. Replace the file / bump the Hub `revision`; bump `version`.
2. `python scripts/verify_models.py --print-hashes` → paste the new `sha256`.
3. **Embedding model or text template changed?** Vectors in the DB are in a different space. Deploy, then run
   `SERVICE_MODE=rebuild` (or `python -m Jobs.rebuild_embeddings`). A changed dimension also needs `EMBEDDING_DIM`; Qdrant
   recreates the collection on a size mismatch.
4. **Intent classifier changed?** It must be trained on the *current* embedding model's output. Evaluate it (§4).
5. Open a PR. CI checks hashes; `ml-quality.yml` runs the evaluation.

## 2. Performance — what was done, and how to measure it

| Technique | Where | Effect / caveat |
|---|---|---|
| **One shared model per process** | `get_embedding_model()`, `get_repo()` | Search, voice search and sync each used to load their own copy of the embedding model and vector client. Now one. Saves memory and removes duplicate load time |
| **Warm-up + `preload_app`** | `create_app()`, `gunicorn_conf.py` | No request pays the cold start; workers share model memory copy-on-write |
| **Model baked into the image** | `Dockerfile` | No ~130 MB download on every container start; offline-safe |
| **Single embedding per search** | `SemanticSearchService` | The same vector feeds the intent gate *and* the search (was two forward passes) |
| **Result cache** (TTL+LRU) and **query-embedding cache** | `repositories/cache.py` | Repeated queries skip embedding + intent + vector search. Switch with `response_cache`. Hit ratio is a metric |
| **Length-sorted micro-batching** | `HuggingFaceEmbeddingService.embed` | Less padding, bounded memory for bulk sync. Tested to give identical vectors to unbatched |
| **`torch.inference_mode`, thread control** | same / `TORCH_NUM_THREADS` | Set threads to your container CPU limit to avoid oversubscription |
| **Batched DDI scoring** | `DDIPredictor.predict_batch` | One forward pass for all candidate pairs |
| **int8 dynamic quantization** (opt-in) | `embedding_quantization` flag | See below |
| **Workers ≈ cores, higher timeout, worker recycling** | `gunicorn_conf.py` | CPU-bound tuning |
| **Non-blocking start-up; dedicated sync process** | `Jobs/`, `SERVICE_MODE=scheduler` | Boot no longer waits for MSSQL |

### int8 quantization — measure before you enable

`FEATURE_EMBEDDING_QUANTIZATION=true` quantizes the encoder's Linear layers to int8 (CPU only; ignored on GPU; needs a
restart). It usually lowers CPU latency and memory, **at the cost of slightly different vectors**. I have verified in tests that
it runs, keeps vectors unit-length and stays close to fp32 on a tiny model — but I could **not** benchmark it on the real
`e5-small` (no Hugging Face access where this was built), so no speed-up number is claimed. Measure on your hardware:

```bash
python scripts/benchmark_embeddings.py        # fp32 vs int8: single-query p50/p95, batch throughput,
                                              # mean/min cosine agreement, and top-5 ranking overlap
```
Enable it only if latency improves **and** `top5_overlap` stays near 1.0. If you enable it, rebuild embeddings so stored
passages and live queries come from the same numeric path.

### Load testing

`python scripts/loadtest.py --url http://localhost:5000/api/v1/semantic-search --json '{"query":"headache"}' -n 300 -c 8`
prints rps and p50/p95/p99. Compare before/after a change; use k6/Locust for capacity planning.

### Not done (candidate next steps)

* **ONNX Runtime / OpenVINO export** of the encoder — typically a larger CPU win than dynamic quantization, but needs
  validation against the real model, which wasn't possible here.
* **A shared (Redis) cache** and a distributed rate limiter.
* **GPU image variant.**

## 3. Reproducibility

Pinned dependencies (`requirements-prod.txt`, all installed together and tested), pinned base image (`bookworm`), CPU torch
version fixed in both Dockerfile and CI, model hashes pinned, image tagged by version **and** commit, build info exported as
`smartcare_build_info{version,git_sha}`. One gap to close: the embedding `revision` is `main` until you pin it.

## 4. Evaluation gate (intent classifier)

`mlops/eval/intent_golden.csv` — 60 labelled queries (30 medical incl. Arabic, 30 not). `scripts/evaluate_intent.py`
embeds them with the real model, runs `intent_model.pkl`, prints accuracy/precision/recall/F1 and every misclassified
query, and exits non-zero below `--min-accuracy` / `--min-recall`. **Recall is the metric to protect**: wrongly rejecting a
medical query is a failed search for a patient; letting a stray non-medical query through is harmless.

`ml-quality.yml` runs it on PRs touching models/registry/eval data. The logic (`App/mlops/evaluation.py`) is unit-tested with
an injected embedder; **the thresholds (0.80 / 0.85) are placeholders I could not calibrate** — run it once, record the
baseline, then set the thresholds just below it and grow the golden set from real (anonymised) production queries.

## 5. Monitoring model health (drift signals)

No labels arrive in production, so the service exports proxies that move when the world or the model changes:

| Metric | Reading it |
|---|---|
| `smartcare_intent_decisions_total{decision}` | share of `rejected` queries rising ⇒ users ask different things, or the classifier/embedding drifted |
| `smartcare_search_top_score` (histogram) | median best-hit similarity falling ⇒ index stale, embedding mismatch, or catalogue drift |
| `smartcare_cache_events_total{cache,event}` | hit-ratio shifts ⇒ traffic pattern change |
| `smartcare_ml_inference_seconds{model}` | per-model latency (`embedding`, `intent`, `yolo`) — regression after a model/dependency change |
| `smartcare_sync_*` | index freshness; skipped products |

Ready-made rules are in `deploy/prometheus/alerts.yml` (`SmartCareIntentRejectRatioHigh`, `SmartCareSearchTopScoreDropped`,
`SmartCareSyncStale`, …); every expression is validated as PromQL. Thresholds are starting points — set them from a week of
your own baseline.

## 6. Retraining loop (manual today)

1. Collect: log misclassified / low-score queries (request ids tie logs to metrics).
2. Train: the intent classifier is trained in `EDA/notebooks/05_med_query_classifier_train_mode.ipynb`; the DDI model offline.
3. Evaluate on the golden set (§4); compare against the current baseline.
4. Register: new file → hash → `registry.yaml` → PR.
5. Roll out: ship the image; use a **percentage-rollout flag** ([12](12-feature-flags.md)) if you add a second model to compare.
6. Watch the §5 metrics; roll back by redeploying the previous tag.

Experiment tracking (MLflow/W&B) and data versioning (DVC) are not wired in; the notebooks remain the training record.
