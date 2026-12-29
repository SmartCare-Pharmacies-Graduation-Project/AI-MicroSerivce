# Developer shortcuts. `make help` lists them.
PY ?= python
IMAGE ?= smartcare-ai:local

.PHONY: help install proto test cov lint repo-map verify-models run run-grpc docker compose bench-embeddings eval-intent clean

help:            ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:         ## install dev dependencies (install torch first, see Docs/02-getting-started.md)
	$(PY) -m pip install -r requirements-dev.txt

proto:           ## generate gRPC stubs from proto/
	$(PY) scripts/gen_proto.py

test: proto      ## run the unit tests
	ENV=testing $(PY) -m pytest

cov: proto       ## run tests with the coverage gate
	ENV=testing $(PY) -m pytest --cov --cov-report=term --cov-report=xml

lint:            ## ruff + repo-map freshness
	$(PY) -m ruff check .
	$(PY) scripts/gen_repo_map.py --check

repo-map:        ## regenerate .agents/context/repo-map.md
	$(PY) scripts/gen_repo_map.py

verify-models:   ## check model files against models/registry.yaml
	$(PY) scripts/verify_models.py

run:             ## REST API (dev server)
	$(PY) wsgi.py

run-grpc: proto  ## gRPC server
	$(PY) -m App.grpc_api.server

docker:          ## build the image
	docker build -t $(IMAGE) .

compose:         ## REST + gRPC + Qdrant
	docker compose up --build

bench-embeddings: ## fp32 vs int8 embedding latency/quality (needs Hugging Face access)
	$(PY) scripts/benchmark_embeddings.py

eval-intent:     ## intent-classifier quality gate (needs Hugging Face access)
	$(PY) scripts/evaluate_intent.py

clean:           ## remove generated/cache files
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov App/grpc_api/generated
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
