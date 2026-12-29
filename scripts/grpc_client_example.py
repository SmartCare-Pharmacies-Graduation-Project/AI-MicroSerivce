#!/usr/bin/env python
"""
Minimal gRPC client — copy it as a starting point.

    python scripts/grpc_client_example.py --target localhost:50051 --api-key $KEY "headache medicine"
"""
import argparse
import sys
from pathlib import Path

import grpc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from App.grpc_api import load_stubs  # noqa: E402

pb2, pb2_grpc = load_stubs()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--target", default="localhost:50051")
    ap.add_argument("--api-key")
    ap.add_argument("--top-k", type=int, default=5)
    ns = ap.parse_args()

    metadata = (("x-api-key", ns.api_key),) if ns.api_key else ()
    with grpc.insecure_channel(ns.target) as channel:
        stub = pb2_grpc.SmartCareAIStub(channel)
        try:
            reply = stub.SemanticSearch(
                pb2.SemanticSearchRequest(query=ns.query, top_k=ns.top_k), metadata=metadata, timeout=30
            )
        except grpc.RpcError as err:
            print(f"{err.code().name}: {err.details()}", file=sys.stderr)
            return 1
    for hit in reply.results:
        print(f"{hit.score:.3f}  {hit.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
