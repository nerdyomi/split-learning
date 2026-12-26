"""Classification metrics computed from a confusion matrix.

Clients send only their confusion matrix (counts) to the server; the server
sums them, so global accuracy and macro-F1 are exact, not an average of
per-client averages.
"""
from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    C = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(C, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return C


def from_confusion(C) -> dict:
    C = np.asarray(C, dtype=np.float64)
    n = C.sum()
    tp = np.diag(C)
    support = C.sum(1)
    predicted = C.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp),
                   where=(precision + recall) > 0)
    present = support > 0
    return {
        "acc": float(tp.sum() / n) if n else 0.0,
        "f1": float(f1[present].mean()) if present.any() else 0.0,
        "recall": recall.tolist(),
        "n": int(n),
    }
