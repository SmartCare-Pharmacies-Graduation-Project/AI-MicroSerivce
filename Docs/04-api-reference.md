# 04 — API Reference (REST)

All endpoints are under `/api/v1`, except `/metrics`. The same operations are available
over gRPC — see [10 — gRPC API](10-grpc.md).

## Conventions

**Authentication.** When the `api_auth` flag is on, send `X-API-Key: <key>` or
`Authorization: Bearer <key>`. Missing/invalid ⇒ `401`. Health endpoints and `/metrics` are
always public. See [13](13-observability-and-security.md).

**Rate limiting.** When `rate_limiting` is on, an exhausted client gets `429` with a
`Retry-After` header (seconds).

**Request id.** Send `X-Request-ID` (or let the service generate one). It is echoed in the
response header and attached to every log line for that request.

**Status codes**

| Code | Meaning |
|---|---|
| 200 / 202 | success / accepted (sync) |
| 400 | invalid input, or a non-medical search query |
| 401 | missing or invalid API key |
| 405 | wrong HTTP method |
| 409 | a sync is already running |
| 413 | body larger than `MAX_UPLOAD_MB` |
| 429 | rate limited |
| 500 | unexpected error — body has a generic message + `error_id`; the details are in the server log under that id |
| 503 | the feature flag is off, or its model isn't loaded |

Every error body is JSON: `{"error": "...", "message": "..."}` (plus `error_id` on 500).

## Health & operations (public, no API key)

### `GET /api/v1/health`
Liveness + build info + flag state (kept for backward compatibility).
```json
{ "status": "healthy", "service": "SmartCare-AI", "timestamp": "2026-11-07T10:00:00+00:00",
  "version": "1.1.0", "git_sha": "ab12cd3", "features": { "semantic_search": true, "chat": true, "...": "..." } }
```

### `GET /api/v1/health/live`
`200 {"status": "alive"}` while the process is up. Use as the **liveness** probe (restart on failure).

### `GET /api/v1/health/ready`
`200` when the service should receive traffic, `503` otherwise. Use as the **readiness** probe
(stop routing on failure, don't restart).
```json
{ "status": "ready",
  "checks": [ {"name": "model_warm_up", "ok": true, "critical": true},
              {"name": "vector_db",     "ok": true, "critical": true} ],
  "ddi_model": "unavailable" }
```
`ddi_model` (`loaded` | `unavailable` | `not_initialized`) is informational and never blocks readiness.

### `GET /metrics`
Prometheus text format. Public by design (Prometheus can't send an app API key) — keep it off
your public gateway. 404 if the `metrics` flag is off. See [13](13-observability-and-security.md).

### `GET /api/v1/models`   (API key when auth is on)
The model registry. Add `?verify=true` to hash the files and report `ok | mismatch | missing | unpinned | remote`.

### `GET /api/v1/features`   (API key when auth is on)
Every flag with its effective value, where that value came from (`default | env | file`),
rollout percentage, whether it needs a restart, and a description.

## `POST /api/v1/semantic-search`

Natural-language product search.

**Request**
```json
{
  "query": "pain relief for elderly patients",
  "top_k": 10,
  "with_vectors": false
}
```
`query` required (1–500 chars). `top_k` 1–100, default 10.

**Response — 200**
```json
{
  "query": "pain relief for elderly patients",
  "top_k": 10,
  "results": [
    { "id": "prod_123", "score": 0.87, "metadata": { "...": "..." } }
  ],
  "total": 1
}
```

Non-medical queries are rejected by an intent classifier before the search
even runs — see [06 — ML Models](06-ml-models.md#intent-classifier).

## `POST /api/v1/similarity/find`

Find products similar to a given product (based on embedding similarity).

**Request**
```json
{
  "product_id": "prod_abc",
  "top_k": 5,
  "score_threshold": 0.75,
  "exclude_self": true
}
```
`score_threshold` optional, `-1.0`–`1.0`.

**Response — 200**
```json
{
  "product_id": "prod_abc",
  "top_k": 5,
  "score_threshold": 0.75,
  "results": [{ "id": "prod_xyz", "score": 0.91 }],
  "total": 1
}
```

## `POST /api/v1/contradictions/check`

Drug-drug interaction check, powered by the MR-GNN model
(see [06 — ML Models](06-ml-models.md#drug-drug-interaction-ddi-model)).

**Request**
```json
{
  "product_id": "prod_warfarin",
  "candidate_ids": ["prod_aspirin", "prod_ibuprofen"],
  "probability_threshold": 0.5,
  "exclude_self": true
}
```
`candidate_ids`: 1–200 items. `probability_threshold`: `0.0`–`1.0`, default
`0.5` — minimum predicted interaction probability to be reported.

**Response — 200**
```json
{
  "product_id": "prod_warfarin",
  "candidates_checked": 2,
  "probability_threshold": 0.5,
  "contradictions": [
    { "id": "prod_aspirin", "score": -0.91, "probability": 0.91, "confidence": "high" }
  ],
  "total": 1
}
```
`score` is `-probability`, so results sort with the strongest interaction
first — this mirrors the sort convention the service used before the GNN
rewrite, so existing consumers sorting on `score` don't need to change.
Candidates with no SMILES on record are silently skipped (logged, not
reported as an error — they simply can't be scored yet).

**Response — 503** if the DDI checkpoint isn't loaded:
```json
{ "error": "ModelUnavailableError", "message": "Drug interaction checking is currently unavailable (DDI model not loaded)." }
```

## `POST /api/v1/voice-search`

Same as semantic search, but the query is spoken audio, transcribed via
Whisper first.

**Request** — `multipart/form-data`
| Field | Type | Notes |
|---|---|---|
| `file` | audio file | required |
| `top_k` | int | optional, default 10 |
| `with_vectors` | bool | optional, default false |

**Response — 200** — same shape as semantic search's response, minus the
`query` field (the transcribed text isn't echoed back).

A transcript that is not a medical query returns `400` (same rule as text search). A
transcription-provider outage returns `500` with an `error_id` — it is no longer disguised as
"zero results".

## `POST /api/v1/chat`

Ask a question about an ingredient/drug, optionally via voice.

**Request** — either:
- `application/json`: `{ "question": "...", "ingredients": ["..."] }` — at
  least one of `question`/`ingredients` required
- `multipart/form-data`: `question` (optional), `ingredients` (repeated
  form field), `audio` (file, required if no `question`)

**Response — 200**
```json
{ "question": "...", "ingredients": ["..."], "answer": "..." }
```

## `POST /api/v1/extract-drug`

Detect drug packaging in a photo and extract active ingredient names (YOLO
+ OCR pipeline — see [06 — ML Models](06-ml-models.md#drug-package-detector-yolo)).

**Request** — `multipart/form-data`, field `file` (image), required.

**Response — 200**
```json
{
  "detections": [{ "bbox": [10, 20, 200, 150], "confidence": 0.94 }],
  "active_ingredients": ["Paracetamol"]
}
```

## `POST /api/v1/sync`

Trigger a vector-DB sync now. **Off by default** — enable the `manual_sync` flag. Requires an
API key when auth is on.

**Request** (optional): `{ "full": true }` — `full` ignores the watermark and re-embeds everything.

| Response | Meaning |
|---|---|
| `202 {"status": "started", "full": false}` | running in a background thread; watch logs / `smartcare_sync_*` metrics |
| `409 {"status": "already_running"}` | one is already in progress *in this process* |
| `503` | `manual_sync` flag is off |

Cross-process exclusion is a deployment concern (run one scheduler) — see
[07](07-data-layer.md#keeping-the-vector-db-in-sync).
