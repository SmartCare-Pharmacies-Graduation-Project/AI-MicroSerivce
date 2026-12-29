#!/usr/bin/env python
"""
Verify model files against models/registry.yaml.

    python scripts/verify_models.py                 # report; exit 1 on mismatch / missing required
    python scripts/verify_models.py --strict        # also fail on unpinned (no sha256) files
    python scripts/verify_models.py --print-hashes  # show the current hash of every file (to pin them)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from App.mlops.registry import ModelRegistry  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default="models/registry.yaml")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--print-hashes", action="store_true")
    ns = ap.parse_args(argv)

    registry = ModelRegistry.from_file(ns.registry, root=ROOT)
    failed = False
    for r in registry.verify_all():
        bad = (not r.ok) or (ns.strict and r.status == "unpinned")
        failed = failed or bad
        print(f"{'FAIL' if bad else ' ok '}  {r.name:<18} {r.status:<9} {r.detail}")
        if ns.print_hashes and r.actual:
            print(f"        sha256: {r.actual}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
