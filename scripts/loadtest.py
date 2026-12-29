#!/usr/bin/env python
"""
Tiny dependency-free HTTP load tester (threads + requests).

    python scripts/loadtest.py --url http://localhost:5000/api/v1/health/live -n 500 -c 20
    python scripts/loadtest.py --url http://localhost:5000/api/v1/semantic-search \
        --json '{"query":"headache medicine"}' --api-key $KEY -n 200 -c 8

Prints throughput, error count and p50/p95/p99 latency. For serious capacity
planning use k6/Locust; this is for quick before/after comparisons.
"""
import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(url, n, c, payload=None, headers=None):
    latencies, errors, lock = [], [], threading.Lock()
    session_local = threading.local()

    def one(_):
        s = getattr(session_local, "s", None) or requests.Session()
        session_local.s = s
        t0 = time.perf_counter()
        try:
            r = s.post(url, json=payload, headers=headers, timeout=60) if payload is not None else s.get(url, headers=headers, timeout=60)
            ok = r.status_code < 400
        except requests.RequestException:
            ok = False
        dt = (time.perf_counter() - t0) * 1000
        with lock:
            latencies.append(dt)
            if not ok:
                errors.append(1)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as pool:
        list(pool.map(one, range(n)))
    wall = time.perf_counter() - start
    latencies.sort()
    pct = lambda p: latencies[min(len(latencies) - 1, int(p / 100 * (len(latencies) - 1)))]  # noqa: E731
    return {"requests": n, "errors": len(errors), "rps": n / wall,
            "p50_ms": pct(50), "p95_ms": pct(95), "p99_ms": pct(99)}


if __name__ == "__main__":
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("-c", type=int, default=10)
    ap.add_argument("--json", help="JSON body (switches to POST)")
    ap.add_argument("--api-key")
    ns = ap.parse_args()
    hdrs = {"X-API-Key": ns.api_key} if ns.api_key else None
    res = run(ns.url, ns.n, ns.c, json.loads(ns.json) if ns.json else None, hdrs)
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}, indent=2))
    sys.exit(1 if res["errors"] else 0)
