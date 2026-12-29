# 06 — ML Models

All model code lives under `App/ML/`. `App/ML/ai_models/` holds one
subfolder per model family, each with a `*_factory.py` that's the only
thing the rest of the app imports — swapping an implementation means
changing one factory, not every call site.

## Embedding model

`App/ML/ai_models/Embeddings/`

`intfloat/e5-small` (384-dim) via `transformers`, used for both search queries and stored product
vectors. E5 requires the `query: ` / `passage: ` prefixes — `embed(texts, prefix)` adds them.
`embedding_factory.get_embedding_model()` returns **one cached instance per process**;
`App/services/EmbeddingService` is the wrapper other services call.

Performance features (details and how to measure them in [11 — MLOps](11-mlops.md)):
length-sorted micro-batching, `torch.inference_mode()`, configurable thread count, an optional int8
dynamic-quantized variant (`embedding_quantization` flag), and a query-embedding cache.

## Intent classifier

`App/ML/ai_models/LogisticRegression/`

A small logistic-regression classifier (scikit-learn pickle, pinned by hash in
`models/registry.yaml`) trained to answer one question: "is
this query actually about medicine?" It runs on the *same* embedding vector
already computed for the search itself (see
[05 — Services § SemanticSearchService](05-services.md#semanticsearchservice))
— no separate forward pass. Off-topic queries are rejected before they ever
reach the vector store.

## Drug-Drug Interaction (DDI) model

`App/ML/ai_models/DDI/`

An MR-GNN (Xu et al., IJCAI 2019) — a graph neural network that takes the
molecular structure of two drugs (as SMILES strings) and predicts the
probability they interact.

| File | Role |
|---|---|
| `model.py` | SMILES → molecular graph conversion (RDKit), and the MR-GNN architecture itself (PyTorch + `torch_geometric`) |
| `inference.py` | `DDIPredictor` — loads a checkpoint, exposes `.predict()` / `.predict_batch()` |
| `ddi_factory.py` | `get_ddi_predictor()` — the only thing callers should import |

**Why a GNN instead of the earlier heuristic:** the previous
`ContradictionService` compared product-description embeddings for
similarity and flagged pairs containing hardcoded "opposite effect" keyword
pairs (e.g. "increase"/"decrease"). That can't reason about actual drug
chemistry — two drugs can read as textually similar and still be
chemically unrelated, or vice versa. The GNN instead operates directly on
molecular structure.

**What it needs that the DB didn't have:** SMILES strings per product.
`App/models/product.py` now has a nullable `Smiles` column
(migration `35e8c436a00d_add_smiles_to_products.py`), synced into the
vector store's payload by `Jobs/sync_products.py` alongside the other
product metadata, and read back via
`VectorRepository.get_product_smiles()`. Products without a SMILES value
yet simply can't be scored — `ContradictionService` skips and logs them
rather than failing the whole request. See
[07 — Data Layer](07-data-layer.md) for the full field.

**Checkpoint:** not included in this repo (a training run's output, not
source code). See `models/README.md` for the expected format and where to
put it. Missing checkpoint → the feature returns `503`, not a crash — see
`ddi_factory.get_ddi_predictor()`.

**Performance:** `predict_batch()` scores every candidate pair in one
forward pass instead of one model call per pair — same "don't pay for N
model calls when one batched call will do" principle used elsewhere in this
codebase (see the semantic search fix in
[05 — Services](05-services.md#semanticsearchservice)).

## Drug-package detector (YOLO)

`App/services/DrugNameExtraction/DrugNameExtractionService.py` loads a
YOLO model (via `ultralytics`) from `YOLO_WEIGHTS`
(`models/drug_detector_yolo.pt` by default) to find text regions on a photo
of a drug package; each region is then OCR'd separately. See
[05 — Services § DrugNameExtractionService](05-services.md#drugnameextractionservice).

## Voice transcription (Whisper)

`App/ML/ai_models/Transcription/` offers two providers behind `transcription_provider_factory`:
`WhisperAPI` (OpenAI, default, needs `OPENAI_API_KEY` when first used) and `WhisperLocalmodel`
(`faster_whisper`, `TRANSCRIPTION_PROVIDER=local`). Both accept a Flask upload or the gRPC byte
adapter. Used by
`VoiceSearchService` to turn spoken queries into text before handing off to
semantic search — see
[05 — Services § VoiceSearchService](05-services.md#voicesearchservice).

## Model integrity & versions

Every model file is listed in `models/registry.yaml` with a version and a pinned SHA-256; see
[11 — MLOps](11-mlops.md). Note: `intent_model.pkl` was trained with scikit-learn **1.8.0** while
`requirements-prod.txt` pins **1.4.2**. It loads and predicts correctly (tested), but scikit-learn
warns that this is unsupported — retrain/re-export on the pinned version, or bump the pin, when
you next touch the classifier.
