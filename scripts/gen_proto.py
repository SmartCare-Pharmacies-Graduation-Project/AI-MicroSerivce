#!/usr/bin/env python
"""
Generate the Python gRPC stubs from proto/ into App/grpc_api/generated/.

    python scripts/gen_proto.py            # (re)generate
    python scripts/gen_proto.py --check    # exit 1 if the .proto is newer than the output

The generated code is git-ignored: it is derived, and committing it invites
version skew between the protoc that wrote it and the protobuf runtime that
loads it. The Dockerfile, CI and `make proto` all run this script, and the gRPC
package regenerates on import if the output is missing (dev convenience).
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTO_DIR = ROOT / "proto"
OUT_DIR = ROOT / "App" / "grpc_api" / "generated"


def proto_files():
    return sorted(PROTO_DIR.rglob("*.proto"))


def is_stale() -> bool:
    outputs = list(OUT_DIR.rglob("*_pb2*.py"))
    if not outputs:
        return True
    newest_proto = max(p.stat().st_mtime for p in proto_files())
    oldest_out = min(p.stat().st_mtime for p in outputs)
    return newest_proto > oldest_out


def generate() -> None:
    import grpc_tools
    from grpc_tools import protoc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args = [
        "protoc", f"-I{PROTO_DIR}", f"-I{Path(grpc_tools.__file__).parent / '_proto'}",
        f"--python_out={OUT_DIR}",
        f"--grpc_python_out={OUT_DIR}", f"--pyi_out={OUT_DIR}",
        *[str(p) for p in proto_files()],
    ]
    if protoc.main(args) != 0:
        raise SystemExit("protoc failed")

    # protoc emits `from smartcare.ai.v1 import x_pb2`; make the package importable
    # and keep the generated tree self-contained under App.grpc_api.generated.
    for init_dir in [OUT_DIR, *[d for d in OUT_DIR.rglob("*") if d.is_dir()]]:
        (init_dir / "__init__.py").touch()
    for py in OUT_DIR.rglob("*_pb2*.py"):
        text = py.read_text()
        fixed = re.sub(
            r"^from smartcare\.", "from App.grpc_api.generated.smartcare.", text, flags=re.M
        )
        if fixed != text:
            py.write_text(fixed)
    print(f"Generated gRPC code in {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ns = ap.parse_args()
    if ns.check:
        sys.exit(1 if is_stale() else 0)
    generate()
