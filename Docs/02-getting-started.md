# 02 — Getting Started

## Prerequisites

* Python **3.11** (the Docker image and CI use 3.11)
* `pip`; Docker + Docker Compose if you want containers
* Optional: ODBC Driver 17 for SQL Server (only needed to talk to MSSQL)
* Internet access on first run — the embedding model (`intfloat/e5-small`, ~130 MB) is downloaded from Hugging Face and cached

## Fastest path: Docker Compose

```bash
cp .env.example .env            # add OPENAI_API_KEY etc. if you want chat / voice
docker compose up --build       # REST :5000, gRPC :50051, Qdrant :6333
curl localhost:5000/api/v1/health/ready
```

Add the sync scheduler (needs `MSSQL_CONNECTION_STRING`) with `--profile sync`, and
Prometheus + Grafana with `--profile observability`.

## From source

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 1. CPU-only PyTorch FIRST. The default PyPI wheel pulls ~3 GB of CUDA libraries.
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Everything else (runtime + dev tools). Same pins the Docker image uses.
pip install -r requirements.txt

# 3. Generate the gRPC stubs (git-ignored, derived from proto/)
make proto            # or: python scripts/gen_proto.py

cp .env.example .env
```

### Run

```bash
make run              # REST dev server on :5000      (python wsgi.py)
make run-grpc         # gRPC server on :50051
curl localhost:5000/api/v1/health
```

Defaults give you FAISS (a local index in `./faiss_index`), all product features on,
auth and rate limiting off. The first start downloads the embedding model.

Try a search once the vector DB has data (see [07](07-data-layer.md) for loading it):

```bash
curl -X POST localhost:5000/api/v1/semantic-search -H 'Content-Type: application/json' \
     -d '{"query": "pain relief for elderly patients", "top_k": 5}'
python scripts/grpc_client_example.py "pain relief for elderly patients"      # same, over gRPC
```

## Tests

```bash
make test             # 266 tests, no network / models / MSSQL needed
make cov              # + coverage gate (88 %)
make lint             # ruff
```

See [09 — Testing](09-testing.md).

## Common first-run gotchas

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: ...generated.smartcare` | Stubs not generated: `make proto` (the gRPC package also generates them on first import) |
| First request/boot is slow | Embedding model downloading. Pre-fetch: `python scripts/download_models.py` |
| `/health/ready` → 503 `model_warm_up` | Models still loading (or warm-up failed — check logs). Not a crash |
| `/contradictions/check` → 503 | No DDI checkpoint at `models/ddi_mrgnn.pt` — expected, see `models/README.md` |
| Chat / voice → 500 "OPENAI_API_KEY is not set" | Set the key; only those features need it |
| Search finds nothing | The vector DB is empty — run `python -m Jobs.sync_products` (needs MSSQL) |
| `pyodbc` import / driver errors | Install `unixodbc` + the Microsoft ODBC driver (the Docker image has them) |
| Changed `.proto`, client can't see the field | Re-run `make proto` and restart the gRPC server |
