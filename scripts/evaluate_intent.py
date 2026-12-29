#!/usr/bin/env python
"""
Quality gate for the intent classifier. Embeds mlops/eval/intent_golden.csv with
the REAL embedding model, runs intent_model.pkl, and fails if it is not good enough.

    python scripts/evaluate_intent.py --min-accuracy 0.90 --min-recall 0.90

Recall matters most: a medical query wrongly rejected is a failed search for a
patient, while a stray non-medical query that slips through is harmless.
Needs network access to the Hugging Face Hub (or a warm HF cache).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from App.mlops.evaluation import evaluate_classifier, load_golden_set  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=str(ROOT / "mlops/eval/intent_golden.csv"))
    ap.add_argument("--model", default=str(ROOT / "App/ML/ai_models/LogisticRegression/intent_model.pkl"))
    ap.add_argument("--min-accuracy", type=float, default=0.90)
    ap.add_argument("--min-recall", type=float, default=0.90)
    ap.add_argument("--json", dest="json_out", help="write the full report here")
    ns = ap.parse_args(argv)

    from App.ML.ai_models.Embeddings.embedding_factory import get_embedding_model

    model = get_embedding_model()
    result = evaluate_classifier(
        joblib.load(ns.model), lambda texts: model.embed(texts, "query"), load_golden_set(ns.golden)
    )
    print(f"n={result.n} accuracy={result.accuracy:.3f} precision={result.precision:.3f} "
          f"recall={result.recall:.3f} f1={result.f1:.3f}")
    for text, expected, predicted in result.errors:
        print(f"  wrong: expected={expected} predicted={predicted} :: {text}")
    if ns.json_out:
        Path(ns.json_out).write_text(json.dumps(result.as_dict(), indent=2))

    ok = result.accuracy >= ns.min_accuracy and result.recall >= ns.min_recall
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
