"""
gRPC front door for SmartCare-AI (same service layer as the REST API).

    python -m App.grpc_api.server

The generated protobuf code lives in ``App/grpc_api/generated`` (git-ignored,
produced by ``scripts/gen_proto.py``). If it is missing — e.g. a fresh clone —
it is generated on first import so ``pip install`` + run just works.
"""
import importlib
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_STUB = _ROOT / "App" / "grpc_api" / "generated" / "smartcare" / "ai" / "v1" / "smartcare_pb2.py"


def ensure_generated() -> None:
    if _STUB.exists():
        return
    subprocess.check_call([sys.executable, str(_ROOT / "scripts" / "gen_proto.py")])
    importlib.invalidate_caches()


def load_stubs():
    """Return (smartcare_pb2, smartcare_pb2_grpc), generating them if needed."""
    ensure_generated()
    pb2 = importlib.import_module("App.grpc_api.generated.smartcare.ai.v1.smartcare_pb2")
    pb2_grpc = importlib.import_module("App.grpc_api.generated.smartcare.ai.v1.smartcare_pb2_grpc")
    return pb2, pb2_grpc
