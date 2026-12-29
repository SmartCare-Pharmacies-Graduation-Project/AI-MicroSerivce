"""
Offline evaluation of the intent classifier ("is this a medical query?").

This is the quality gate that runs before a new ``intent_model.pkl`` (or a new
embedding model, which changes the classifier's input space) is allowed to ship:
embed a labelled golden set, run the classifier, compare to thresholds.

The embedder is injected, so the logic is unit-testable offline; the CLI
(`scripts/evaluate_intent.py`) wires in the real embedding model.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Embedder = Callable[[List[str]], np.ndarray]


@dataclass
class EvalResult:
    n: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int
    errors: List[Tuple[str, int, int]]  # (text, expected, predicted)

    def as_dict(self) -> Dict:
        d = asdict(self)
        d["errors"] = [{"text": t, "expected": e, "predicted": p} for t, e, p in self.errors]
        return d


def load_golden_set(path: Path | str) -> List[Tuple[str, int]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [(r["text"].strip(), int(r["label"])) for r in csv.DictReader(fh) if r["text"].strip()]
    if not rows:
        raise ValueError(f"golden set {path} is empty")
    return rows


def evaluate_classifier(classifier, embed: Embedder, rows: Sequence[Tuple[str, int]]) -> EvalResult:
    """`classifier.predict(matrix) -> labels` (a scikit-learn estimator). Label 1 = medical."""
    texts = [t for t, _ in rows]
    y_true = np.array([y for _, y in rows])
    y_pred = np.asarray(classifier.predict(np.asarray(embed(texts)))).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    errors = [(t, int(e), int(p)) for t, e, p in zip(texts, y_true, y_pred) if e != p]
    return EvalResult(len(rows), float((y_pred == y_true).mean()), precision, recall, f1, tp, fp, tn, fn, errors)
