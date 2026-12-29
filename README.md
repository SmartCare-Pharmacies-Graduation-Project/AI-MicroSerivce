<div align="center">

# 💊 SmartCare-AI

**The AI microservice behind a smarter, safer online pharmacy.**

Semantic drug search · similarity recommendations · GNN-powered drug-interaction detection · Voice search · LLM interface for medical questions only

**REST + gRPC · feature flags · Prometheus metrics · model registry · Docker Hub CI/CD**

[![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![gRPC](https://img.shields.io/badge/gRPC-ready-244c5a?logo=grpc&logoColor=white)](Docs/10-grpc.md)
[![Tests](https://img.shields.io/badge/tests-266_passing-brightgreen)](Docs/09-testing.md)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License](https://img.shields.io/badge/license-TBD-lightgrey)](#)

</div>

> ⚠️ **SmartCare-AI is advisory only.** It never prescribes medication or
> makes an autonomous medical decision — every AI output is a suggestion a
> human can inspect, question, and override.

---

## What it does

| | |
|---|---|
| 🔎 **Semantic search** | Find products by *meaning*, not keyword — `"something for headache that's gentle on the stomach"` |
| 🧬 **Drug-drug interaction detection** | An MR-GNN graph neural network reasons about actual molecular structure, not just text similarity |
| 🧪 **Similar-drug recommendations** | Vector-similarity search over the product catalog |
| 🎙️ **Voice search** | Speak the query — Whisper transcribes, then it's a normal semantic search |
| 💬 **Chat** | Ask a natural-language question about an ingredient or drug |
| 📸 **Drug-package extraction** | Point a camera at a package — YOLO finds the label, OCR reads the active ingredients |

Full request/response shapes for every endpoint:
**[→ REST: Docs/04-api-reference.md](Docs/04-api-reference.md)** · **[→ gRPC: Docs/10-grpc.md](Docs/10-grpc.md)**

## Production features

| | |
|---|---|
| 🔌 **Two front doors, one brain** | REST (Flask/Gunicorn) **and** gRPC ([`proto/`](proto/smartcare/ai/v1/smartcare.proto)) run the same service layer — health, reflection, TLS, auth, graceful shutdown |
| 🚦 **Feature flags** | per-feature kill switches + operational switches; hot-reload from a JSON file, sticky % rollouts → [Docs/12](Docs/12-feature-flags.md) |
| 🧠 **MLOps** | model registry with SHA-256 pins, boot-time integrity check, int8 quantization option, intent-model evaluation gate, drift metrics + alert rules → [Docs/11](Docs/11-mlops.md) |
| 📈 **Observability** | structured JSON logs with request ids, Prometheus metrics (REST multi-worker + gRPC), liveness/readiness probes → [Docs/13](Docs/13-observability-and-security.md) |
| 🔐 **Security** | API-key auth (hashed keys supported), token-bucket rate limiting, upload caps, no error leakage, non-root container |
| 🚀 **CI/CD** | GitHub Actions: lint → tests+coverage → image smoke test → Trivy scan → Docker Hub (semver + sha tags) → Release → deploy hook → [Docs/08](Docs/08-deployment-and-cicd.md) |
| 🤖 **AI-agent ready** | [`AGENTS.md`](AGENTS.md) + [`.agents/`](.agents/README.md): architecture, commands, playbooks, gotchas, generated repo map |

---

## Where it sits

```
Flutter App
   │
   ▼
.NET Backend        (auth, orders, users — system of record)
   │
   ▼
SmartCare-AI  ◄── you are here (REST + gRPC, stateless, this repo)
   │
   ├──► MSSQL             product catalog (read-only)
   ├──► FAISS / Qdrant     vector search — derived, rebuildable
   ├──► MR-GNN model        drug-drug interaction, local inference
   ├──► YOLO model          drug-package detection, local inference
   └──► OpenAI API          chat + Whisper transcription
```

MSSQL is the one thing that must never be out of sync with reality —
everything else here is derived from it and can be rebuilt.
Full breakdown: **[→ Docs/01-architecture.md](Docs/01-architecture.md)**

---

## Quickstart

**Docker (fastest)**
```bash
cp .env.example .env
docker compose up --build            # REST :5000 · gRPC :50051 · Qdrant :6333
curl localhost:5000/api/v1/health/ready
```

**From source**
```bash
python -m venv .venv && source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
make proto && cp .env.example .env
make run                              # REST dev server  (or: make run-grpc)
make test                             # 266 tests, offline
```

Full walkthrough: **[→ Docs/02-getting-started.md](Docs/02-getting-started.md)**

---

## Documentation

| Page | |
|---|---|
| [01 — Architecture](Docs/01-architecture.md) | Request flow, layers, REST/gRPC/scheduler roles |
| [02 — Getting Started](Docs/02-getting-started.md) | Local setup, running tests, running Docker |
| [03 — Configuration](Docs/03-configuration.md) | Every environment variable, explained |
| [04 — REST API](Docs/04-api-reference.md) | Every endpoint, auth, status codes |
| [05 — Services](Docs/05-services.md) | What each service class does and why |
| [06 — ML Models](Docs/06-ml-models.md) | Embedding model, intent classifier, the DDI GNN, YOLO, Whisper |
| [07 — Data Layer](Docs/07-data-layer.md) | MSSQL, vector DB, the cache, the sync job |
| [08 — Deployment & CI/CD](Docs/08-deployment-and-cicd.md) | Docker, Compose, topology, GitHub Actions → Docker Hub |
| [09 — Testing](Docs/09-testing.md) | How the suite is organised, what it does *not* cover |
| [10 — gRPC API](Docs/10-grpc.md) | Contract, status codes, Python / grpcurl / .NET clients |
| [11 — MLOps & Performance](Docs/11-mlops.md) | Registry, integrity, quantization, evaluation, drift |
| [12 — Feature flags](Docs/12-feature-flags.md) | Kill switches, hot reload, rollouts |
| [13 — Observability & Security](Docs/13-observability-and-security.md) | Metrics, logs, alerts, auth, rate limits |
| [14 — Operations runbook](Docs/14-operations-runbook.md) | Symptom → cause → fix |

`Docs/legacy/` holds earlier design-phase notes, kept for history — the
numbered pages above describe the code as it actually exists today.

---

## Project layout

```
SmartCare-AI/
├── App/
│   ├── api/                REST: v1/routes (blueprints) + middleware (request id, auth, rate limit, metrics)
│   ├── grpc_api/           gRPC: servicer, interceptor, server, byte-upload adapter (+ generated/ stubs, git-ignored)
│   ├── services/           Use-case orchestration (one folder per feature) — ALL business logic
│   ├── ML/ai_models/       Embeddings · intent classifier · DDI (MR-GNN) · Transcription
│   ├── ML/preprocessing/   Text cleaning, chunking, language detection
│   ├── mlops/              Model registry (hash pins), evaluation, benchmark helpers
│   ├── repositories/       MSSQL + vector DB (FAISS/Qdrant) + cache — the only layer that knows them
│   ├── security/           API-key authenticator, token-bucket limiter
│   ├── observability/      Logging, Prometheus metrics, readiness
│   ├── config/             Env-driven settings + feature flags
│   ├── models/ schemas/ utils/
│   └── tests/              266 offline tests
├── proto/                  gRPC contract (source of truth)
├── Jobs/                   MSSQL → vector sync (scheduler / one-shot / rebuild)
├── models/                 Model files + registry.yaml
├── mlops/eval/             Golden set for the intent-classifier quality gate
├── scripts/                gen_proto, verify_models, evaluate_intent, benchmark, loadtest, healthcheck…
├── deploy/                 Prometheus config + alert rules, sample feature-flag file
├── docker/                 entrypoint (SERVICE_MODE) + healthcheck
├── .github/                workflows: ci, cd (Docker Hub), ml-quality · dependabot · PR template
├── .agents/ + AGENTS.md    Context pack for AI coding agents
├── Docs/                   Human documentation
├── Dockerfile · docker-compose.yml · Makefile · gunicorn_conf.py
└── alembic/                DB migrations
```

---

## Safety by design

- Products with no SMILES on record simply can't be scored by the DDI
  model — skipped and logged, never silently guessed at
- A missing/not-yet-trained model checkpoint degrades that one feature to
  `503`, not a crashed service
- Internal errors never leak exception details to API clients — see
  [01 — Architecture § Error handling](Docs/01-architecture.md#error-handling-convention)
- Feature flags let any capability be switched off without a redeploy — or without even a restart, via the flag file
- Model files are hash-pinned; tampering is detectable before a pickle is loaded
- Auth, rate limits and upload caps protect the endpoints that spend money (chat, Whisper, OCR)

## Non-goals

SmartCare-AI does **not** diagnose disease, prescribe medication, or act
autonomously. It assists — a human always makes the final call.

## Contributing

- Match the existing service/interface/factory pattern — see
  [05 — Services](Docs/05-services.md)
- Add or update tests for any behavior change — see
  [09 — Testing](Docs/09-testing.md)
- Update the relevant `Docs/` page in the same PR as the code change it
  describes
- API-visible change? Update REST **and** `proto/` (additive only) — see
  [`.agents/playbooks/`](.agents/playbooks/add-rest-endpoint-and-grpc-rpc.md)
- `make test lint` must pass; CI runs the same commands
# 👨‍💻 Core Team

**SmartCare** is developed as a **Bachelor’s Graduation Project**, combining AI, backend engineering, and mobile application development to build an intelligent and safer online pharmacy platform.

| Team Member              | Role                              | Key Responsibilities                                                                                               |
| ------------------------ | --------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Kyrillos Maher**       | Team Lead · Backend & AI Engineer | Leads the project and develops the **SmartCare-AI microservice** and **Order & Payment APIs** in the .NET backend. |
| **Kyrillos Anis Bekhit** | .NET Backend Developer            | Develops and maintains the **Catalog APIs** and related backend functionality.                                     |
| **Steven Ayad Wassif**   | Flutter Developer                 | Designs and develops the **Customer/User Mobile Application** using Flutter.                                       |
| **Mark Ayman Samir**     | Flutter Developer                 | Designs and develops the **Pharmacists Mobile Application** using Flutter.                                     |

## 🎓 Academic Supervision

The project is developed under the academic supervision of:

| Role                   | Name                                 |
| ---------------------- | ------------------------------------ |
| **Project Supervisor** | **Dr. Nashwa Mohammed Abdelghaffar** |
| **Teaching Assistant** | **El Hussien Ahmed**                 |


**[→Main Project Documentation](https://app.notion.com/p/SmartCare-Pharmacy-System-331472aed9de809dac5fccd95315c631)**