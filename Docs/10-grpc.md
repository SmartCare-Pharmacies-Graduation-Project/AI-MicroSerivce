# 10 — gRPC API

The service exposes the same capabilities over gRPC so other microservices (the .NET backend in particular) can call
it with a typed, binary, HTTP/2 contract instead of hand-written JSON. REST stays available; both run the **same
service layer** ([01](01-architecture.md)).

* Contract: [`proto/smartcare/ai/v1/smartcare.proto`](../proto/smartcare/ai/v1/smartcare.proto) — the source of truth
* Package/service: `smartcare.ai.v1.SmartCareAI`
* Server: `python -m App.grpc_api.server`, or `SERVICE_MODE=grpc` in the image
* Default port `50051`; Prometheus metrics on `9100`

## RPCs

| RPC | Request → Response | REST equivalent |
|---|---|---|
| `SemanticSearch` | `SemanticSearchRequest` → `SearchResponse` | `POST /semantic-search` |
| `VoiceSearch` | `VoiceSearchRequest` (audio **bytes**) → `SearchResponse` | `POST /voice-search` |
| `FindSimilar` | `FindSimilarRequest` → `FindSimilarResponse` | `POST /similarity/find` |
| `CheckContradictions` | `CheckContradictionsRequest` → `CheckContradictionsResponse` | `POST /contradictions/check` |
| `Chat` | `ChatRequest` → `ChatResponse` | `POST /chat` |
| `ExtractDrug` | `ExtractDrugRequest` (image **bytes**) → `ExtractDrugResponse` | `POST /extract-drug` |
| `GetFeatureFlags` | `GetFeatureFlagsRequest` → `GetFeatureFlagsResponse` | `GET /features` |
| `grpc.health.v1.Health/Check` | standard | `GET /health/ready` |

All are unary. Differences from REST, deliberately small: search-hit `metadata` is **flattened**
(`SearchHit.metadata` holds the product metadata directly; REST nests it one level deeper), and `VoiceSearch`
returns an empty `query` (the transcript is not returned, as in REST).

Fields where "unset" differs from zero are `optional` (`score_threshold`, `exclude_self`, `probability_threshold`,
`question`). `top_k = 0` means "use the default (10)". Validation rules are the REST ones — they come from the
same Pydantic models.

## Status codes

| Situation | gRPC status |
|---|---|
| bad input; non-medical query | `INVALID_ARGUMENT` |
| missing/invalid API key | `UNAUTHENTICATED` |
| rate limited | `RESOURCE_EXHAUSTED` (message says when to retry) |
| feature flag off; model not loaded (e.g. no DDI checkpoint) | `UNAVAILABLE` |
| anything unexpected | `INTERNAL`, message contains `error_id=…` (details only in server logs) |

## Metadata (headers)

| Key | Direction | Meaning |
|---|---|---|
| `x-api-key` or `authorization: Bearer <key>` | request | API key (when `api_auth` is on) |
| `x-request-id` | request / **trailing** response | correlation id; generated if absent and returned in trailing metadata |

Health-check and reflection calls need no key and aren't rate limited.

## Calling it

**Python** (see `scripts/grpc_client_example.py`)
```python
import grpc
from App.grpc_api import load_stubs
pb2, pb2_grpc = load_stubs()

with grpc.insecure_channel("localhost:50051") as ch:          # grpc.secure_channel(...) with TLS
    stub = pb2_grpc.SmartCareAIStub(ch)
    reply = stub.SemanticSearch(
        pb2.SemanticSearchRequest(query="headache medicine", top_k=5),
        metadata=(("x-api-key", KEY),), timeout=30)
    for hit in reply.results:
        print(hit.id, hit.score)
```

**grpcurl** (server reflection is on by default, so no `.proto` needed)
```bash
grpcurl -plaintext localhost:50051 list
grpcurl -plaintext -H 'x-api-key: KEY' -d '{"query":"headache medicine","top_k":3}' \
        localhost:50051 smartcare.ai.v1.SmartCareAI/SemanticSearch
grpcurl -plaintext localhost:50051 grpc.health.v1.Health/Check
```

**.NET** (the consumer in this architecture): add the `.proto` to the backend and let `Grpc.Tools` generate the client.
```xml
<ItemGroup>
  <PackageReference Include="Grpc.Net.Client" Version="2.*" />
  <PackageReference Include="Google.Protobuf" Version="3.*" />
  <PackageReference Include="Grpc.Tools" Version="2.*" PrivateAssets="All" />
  <Protobuf Include="Protos\smartcare\ai\v1\smartcare.proto" GrpcServices="Client" />
</ItemGroup>
```
```csharp
using var channel = GrpcChannel.ForAddress("http://smartcare-ai:50051");
var client = new SmartCareAI.SmartCareAIClient(channel);
var headers = new Metadata { { "x-api-key", apiKey } };
var reply = await client.SemanticSearchAsync(
    new SemanticSearchRequest { Query = "headache medicine", TopK = 5 },
    headers, deadline: DateTime.UtcNow.AddSeconds(30));
```
Always set a **deadline** — inference can be slow, and an unbounded call ties up a server thread.

## Operating it

* **Health:** the server reports `NOT_SERVING` until models are warm, `SERVING` after, and `NOT_SERVING` again when
  shutting down. Use it as the readiness probe.
* **Graceful shutdown:** SIGTERM → health flips → in-flight calls get `GRPC_SHUTDOWN_GRACE_SECONDS` → exit 0
  (measured: ~0.1 s when idle).
* **TLS:** set `GRPC_TLS_CERT_FILE` + `GRPC_TLS_KEY_FILE`, or terminate at your mesh/ingress. Without them the server
  logs a warning and serves plaintext.
* **Message size:** `GRPC_MAX_MESSAGE_MB` (25) bounds audio/image payloads. Clients may need a matching
  `MaxReceiveMessageSize`/`MaxSendMessageSize`.
* **Concurrency:** `GRPC_MAX_WORKERS` threads in one process. PyTorch inference releases the GIL, but for more parallelism
  run more replicas rather than more threads.
* **Metrics:** `smartcare_grpc_requests_total{method,code}` and `smartcare_grpc_request_duration_seconds` on `:9100/metrics`.
* **Kill switch:** the `grpc_api` flag is read once at start; when off the server refuses to start (exit 3).

## Evolving the contract

1. Edit the `.proto`. **Never renumber or reuse a field number**; add new fields with new numbers; never change a
   field's type.
2. A breaking change means a new package (`smartcare.ai.v2`) served alongside `v1`.
3. `make proto` regenerates the Python stubs (git-ignored, derived). CI regenerates them, and a test fails if the
   service's RPC list and the stubs disagree.
4. Update `App/grpc_api/servicer.py`, add a test in `test_grpc_api.py`, update this page, and tell the .NET team to
   refresh their copy of the `.proto`.
