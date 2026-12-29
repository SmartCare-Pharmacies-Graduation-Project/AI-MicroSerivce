# 12 — Feature flags

Flags let you switch a capability or a platform behaviour on/off, or roll it out gradually, **without redeploying** — and
without even restarting, if you use the flag file.

## Resolution order (first match wins)

1. **Override file** — JSON at `$FEATURE_FLAGS_FILE`. Re-read when its mtime changes (checked at most every 2 s).
2. **Environment variable** — `FEATURE_<NAME>` (`true/1/yes/on` or `false/0/no/off`; anything else is ignored).
3. **Default** in `App/config/feature_flags.py::FLAG_DEFINITIONS`.

Evaluation happens **per request**, so a change takes effect on the next call in *every* worker and replica that sees the
file (mount it as a ConfigMap/volume). A missing file means "no overrides"; a malformed file keeps the last good copy — a typo
can't take the service down.

## The flags

| Flag | Default | Restart? | Effect when off |
|---|---|---|---|
| `semantic_search` | on | no | REST 503 / gRPC `UNAVAILABLE` for search; skips warm-up of the search stack |
| `drug_intelligence` | on | no | reserved umbrella flag (readiness check input) |
| `contraindications` | on | no | DDI endpoint unavailable |
| `voice_search` | on | no | voice search unavailable |
| `chat` | on | no | chat unavailable |
| `drug_extraction` | on | no | image extraction unavailable |
| `manual_sync` | **off** | no | `POST /sync` returns 503 (on = allowed) |
| `grpc_api` | on | **yes** | gRPC server refuses to start (exit 3) |
| `api_auth` | **off** | no | API-key check disabled (on = required, fail-closed if no keys configured) |
| `rate_limiting` | **off** | no | no throttling |
| `metrics` | on | no | `/metrics` → 404, nothing recorded |
| `response_cache` | on | no | every search recomputed |
| `embedding_quantization` | **off** | **yes** | fp32 encoder (on = int8, CPU only) |
| `model_checksum_verification` | **off** | **yes** | no integrity check at boot / before unpickling |

`GET /api/v1/features` (or the `GetFeatureFlags` RPC) shows each flag's effective value, **source** (`default|env|file`),
rollout percentage, restart requirement and description.

## The override file

```json
{
  "chat": false,
  "voice_search": { "enabled": true, "rollout_percent": 25 },
  "api_auth": true
}
```

* `true/false` — hard on/off.
* `{"enabled": true, "rollout_percent": N}` — on for ~N % of **keys**. `is_enabled("voice_search", key=user_id)` hashes
  `flag:key` into a stable bucket 0–99, so a given user keeps the same answer as you raise N from 5 → 25 → 100
  (**sticky**). Without a `key` a partial rollout evaluates to **off** (fail closed — a 25 % rollout never silently becomes
  100 %).
* Unknown keys (like `_comment`) are ignored. Remove a key to fall back to env/default.

`deploy/feature-flags.json` is a starter; `docker-compose.yml` mounts it at `/etc/smartcare/feature-flags.json`.

> Note: the shipped routes call `FeatureFlags.is_enabled(name)` with no key, so today a percentage rollout would read as
> "off" there. To use rollouts, pass a stable identifier at the call site (e.g. the authenticated client id —
> `g.client_id` on REST — or a header the .NET backend forwards). The mechanism and its tests are in place; the wiring is
> per-feature because only you know the right key.

## Using flags in code

```python
from App.config.feature_flags import FeatureFlags
if not FeatureFlags.is_enabled("my_feature"):
    return jsonify({"error": "Feature disabled", "message": "..."}), 503
```
gRPC handlers get the same check from the decorator: `@_rpc("MyRpc", feature="my_feature")`.

**Adding a flag:** add a `FlagDefinition` to `FLAG_DEFINITIONS`, use it, add `FEATURE_<NAME>` to `.env.example`, a row to the
table above, and a test. Delete flags once a feature is permanently on — stale flags are debt.

**Good uses:** kill-switch an expensive or failing dependency (chat when the LLM provider is down); dark-launch a new model;
turn on `rate_limiting` during abuse without a deploy. **Bad uses:** authorisation (use API keys), or anything that must differ
per request in a way the flag system can't see.
