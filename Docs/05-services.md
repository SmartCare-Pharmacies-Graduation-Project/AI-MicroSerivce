# 05 — Services

`App/services/*` is the orchestration layer: each service implements an
interface (`I*Service.py` in the same folder), is resolved via
`App/services/service_providers.py`, and is the only place business logic
about a feature lives. Services talk to repositories for data and to
`App/ML/ai_models/*` for inference — they never touch SQLAlchemy or a
vector-DB client directly.

## SemanticSearchService

`App/services/SemanticSearchService/semantic_search_service.py`

1. Clean the query text (`App/ML/preprocessing/text_cleaner.py`)
2. Detect language
3. Check the result cache (`App/repositories/cache.py`, switchable with the
   `response_cache` flag) — identical queries within the TTL window skip everything
   below entirely. Hits/misses are exported as `smartcare_cache_events_total`
4. Embed the query **once** (`EmbeddingService`)
5. Run that same embedding through the intent classifier
   (`is_medical_query`) to reject off-topic queries — rejecting here, before
   the vector search, is what makes this a *medical* product search rather
   than a general one
6. Vector search against the configured store (FAISS or Qdrant)
7. Record quality signals (`smartcare_intent_decisions_total`, `smartcare_search_top_score`),
   cache and return

A rejected (non-medical) query returns `{"success": False, "error": ...}` instead of a list and
is **not** cached; REST turns it into `400`, gRPC into `INVALID_ARGUMENT`.

Steps 4–5 used to run the embedding model twice (once for intent, once for
search) — fixed to reuse one embedding, since that's the expensive part of
the whole pipeline.

## VoiceSearchService

`App/services/VoiceSearch/Voice_search_service.py`

Thin wrapper: transcribe the uploaded audio (`App/ML/ai_models/Transcription` —
OpenAI Whisper by default, `TRANSCRIPTION_PROVIDER=local` for faster-whisper), then hand the
text straight to `SemanticSearchService.search()`. Provider errors propagate (500 + `error_id`);
a rejected non-medical transcript becomes a `ValidationError` (400). It's constructed *with* a
`SemanticSearchService` instance (dependency injection via
`service_providers.py`) rather than building its own, so both services
share the same embedding-model singleton and cache.

## SimilarityService

`App/services/SimilarityService/drug_similars_service.py`

Given a `product_id`, fetches its stored vector and runs a vector-similarity
search against everything else in the store, optionally filtered by
`score_threshold` and excluding the product itself. No ML inference at
request time — the embedding was already computed when the product was last
synced (see [07 — Data Layer](07-data-layer.md)).

## ContradictionService

`App/services/ContradictionService/drug_Contradiction_service.py`

Drug-drug interaction checking, powered by the MR-GNN graph neural network
(see [06 — ML Models](06-ml-models.md#drug-drug-interaction-ddi-model)) —
replaced an earlier text-similarity + hardcoded "opposite effect" keyword
heuristic, which couldn't reason about actual drug chemistry.

1. Look up the query product's SMILES string (`vector_repo.get_product_smiles`)
2. Look up SMILES for every candidate; candidates with none on record are
   logged and skipped (not treated as an error — they just aren't scorable
   yet, likely not backfilled)
3. Score **all** remaining pairs in a single batched GNN forward pass
   (`predictor.predict_batch`) rather than one model call per candidate
4. Keep results at or above `probability_threshold`, sorted by
   `-probability` (strongest interaction first)

If the DDI checkpoint isn't loaded, the constructor logs a warning and
`find_all_contradictions()` raises `ModelUnavailableError` (→ HTTP 503)
rather than crashing — see `App/ML/ai_models/DDI/ddi_factory.py`.

## DrugNameExtractionService

`App/services/DrugNameExtraction/DrugNameExtractionService.py`

Given a photo of a drug package:
1. YOLO detects bounding boxes of text/label regions
2. Each region is cropped and sent to an OCR API (OCR.space)
3. Extracted text is de-duplicated and returned alongside the raw detections

## ChatService

`App/services/Chat/ChatService.py`

Wraps a chat-completion call (model from `CHAT_MODEL`, with `CHAT_MAX_TOKENS` and
`CHAT_TIMEOUT_SECONDS`) with a retry loop: up to 3 attempts
with exponential backoff (0.5s, 1s) between them, so a transient rate-limit
or network blip doesn't turn into 3 identical calls fired back-to-back.

## EmbeddingService

`App/services/EmbeddingService/embedding_service.py`

Thin wrapper around whichever embedding backend
`App/ML/ai_models/Embeddings/embedding_factory.py` returns (currently a Hugging Face
`intfloat/e5-small` encoder — one shared instance per process). Single-query embeddings
(`embed_text`) are cached by `(prefix, text)`; bulk embedding (`embed_texts`, used by the sync job)
is not. Every other service that needs an
embedding goes through this, not the model directly — swapping the
underlying model is a one-file change.

## SyncService + SyncRunner

`App/services/Sync_vector_Db/` — incremental MSSQL → vector-DB sync; see
[07 — Data layer](07-data-layer.md#keeping-the-vector-db-in-sync). `SyncRunner` guarantees at most one
sync per process and lets the REST endpoint / scheduler start one without blocking.

## service_providers.py

The composition root. Concrete classes are imported lazily inside each getter, so importing
the module is cheap and key-free. Every `get_*_service()` function here is
`@lru_cache(maxsize=1)` (`clear_service_cache()` resets them — used by tests) — see
[01 — Architecture § Why services are singletons](01-architecture.md#why-services-are-singletons-not-per-request)
for why that matters for anything wrapping a loaded ML model.
