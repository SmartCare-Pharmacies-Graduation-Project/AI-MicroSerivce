# SmartCare-AI Docs

Start with **[01 — Architecture](01-architecture.md)**; jump to whatever you need after that.

| # | Page | Read it when you want to… |
|---|---|---|
| 01 | [Architecture](01-architecture.md) | understand how a request flows through REST / gRPC → services → models |
| 02 | [Getting started](02-getting-started.md) | run it locally (venv, Docker or Compose) in 10 minutes |
| 03 | [Configuration](03-configuration.md) | look up an environment variable |
| 04 | [REST API reference](04-api-reference.md) | integrate over HTTP |
| 05 | [Services](05-services.md) | change business logic |
| 06 | [ML models](06-ml-models.md) | understand / swap a model |
| 07 | [Data layer](07-data-layer.md) | touch MSSQL, FAISS/Qdrant, the cache, or the sync job |
| 08 | [Deployment & CI/CD](08-deployment-and-cicd.md) | ship it: Docker, Docker Hub, GitHub Actions, scaling |
| 09 | [Testing](09-testing.md) | run or write tests |
| 10 | [gRPC API](10-grpc.md) | integrate as a microservice over gRPC (incl. .NET) |
| 11 | [MLOps & performance](11-mlops.md) | model registry, integrity, quantization, evaluation, drift monitoring |
| 12 | [Feature flags](12-feature-flags.md) | kill-switch a feature or roll one out gradually |
| 13 | [Observability & security](13-observability-and-security.md) | metrics, logs, alerts, API keys, rate limits, TLS |
| 14 | [Operations runbook](14-operations-runbook.md) | something is broken at 3 a.m. |

**For AI coding agents:** read [`/AGENTS.md`](../AGENTS.md) and the [`/.agents/`](../.agents/README.md)
folder first — they are a compressed, always-current map of this repo.

Older, aspirational design notes live in `Docs/legacy/` (they describe a layer that does not exist yet).
