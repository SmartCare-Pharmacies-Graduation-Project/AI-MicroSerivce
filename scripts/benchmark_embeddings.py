#!/usr/bin/env python
"""
Measure whether int8 quantization is worth it ON YOUR HARDWARE AND DATA.

    python scripts/benchmark_embeddings.py [--texts file.txt] [--runs 30]

Loads the embedding model twice (fp32, int8) and reports single-query latency,
batch throughput, and — more importantly — how much the vectors and the top-k
rankings change. Enable `embedding_quantization` only if latency improves and
`topk_overlap` stays close to 1.0. Needs the Hugging Face Hub (or a warm cache).
"""
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from App.mlops.benchmark import cosine_agreement, latency_stats, topk_overlap  # noqa: E402

DEFAULT_TEXTS = [
    "headache medicine that is gentle on the stomach", "paracetamol dosage for children",
    "can i take ibuprofen with aspirin", "side effects of omeprazole", "cream for fungal skin infection",
    "antibiotic for throat infection", "nasal spray for blocked nose", "vitamin d supplement for bone health",
] * 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", help="one text per line (default: built-in medical queries)")
    ap.add_argument("--runs", type=int, default=30)
    ns = ap.parse_args(argv)
    texts = Path(ns.texts).read_text().splitlines() if ns.texts else DEFAULT_TEXTS

    from App.ML.ai_models.Embeddings.embedding_model import HuggingFaceEmbeddingService

    fp32 = HuggingFaceEmbeddingService(quantize=False)
    int8 = HuggingFaceEmbeddingService(quantize=True)
    for name, m in (("fp32", fp32), ("int8", int8)):
        single = latency_stats(lambda: m.embed([texts[0]], "query"), runs=ns.runs)
        batch = latency_stats(lambda: m.embed(texts, "passage"), runs=max(5, ns.runs // 5))
        print(f"{name}: single p50={single['p50_ms']:.1f}ms p95={single['p95_ms']:.1f}ms | "
              f"batch({len(texts)}) p50={batch['p50_ms']:.0f}ms "
              f"({len(texts) / (batch['p50_ms'] / 1000):.0f} texts/s)")

    a, b = fp32.embed(texts, "passage"), int8.embed(texts, "passage")
    print("agreement:", {k: round(v, 4) for k, v in cosine_agreement(a, b).items()},
          "top5_overlap=%.3f" % topk_overlap(a, b, a, k=min(5, len(texts))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
