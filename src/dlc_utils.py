"""Shared helpers for the DLC Assignment 1 notebooks (Parts B, C and D).

Every model uses the same functions, so the metrics, the threshold rule and the
timing method are identical for Logistic Regression, the tree model and the MLP.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

SEEDS = [42, 1024, 2026]     # seeds for the multi-seed runs in Part D
FPR_MAX = 0.01               # false alarm budget: at most 1% of benign flows may raise an alarm
SPLITS = ["train", "val", "test", "shift"]


def load_split(proc_dir, name):
    """Load the arrays that notebook 01 saved. Returns X, y and the metadata table."""
    proc_dir = Path(proc_dir)
    X = np.load(proc_dir / f"X_{name}.npy")
    y = np.load(proc_dir / f"y_{name}.npy").astype("int64")
    meta = pd.read_parquet(proc_dir / f"meta_{name}.parquet")
    return X, y, meta


def select_threshold(y_val, score_val, fpr_max=FPR_MAX):
    """Pick the operating point on the Validation set.

    Rule: the highest Recall that keeps the FPR at or below fpr_max.
    The threshold is chosen once on Validation and then locked for Test and the shift slice.
    """
    fpr, tpr, thresholds = roc_curve(y_val, score_val)
    allowed = np.where(fpr <= fpr_max)[0]
    best = allowed[np.argmax(tpr[allowed])]      # the last allowed point has the highest recall
    return float(thresholds[best])


def evaluate(y_true, score, threshold):
    """Threshold free and threshold based metrics for the attack class (label 1)."""
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "f1": f1_score(y_true, pred, zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "threshold": float(threshold),
    }


def per_class_recall(labels, score, threshold):
    """Recall for every attack class, and the false alarm rate for BENIGN."""
    labels = np.asarray(labels)
    alarm = score >= threshold
    rows = []
    for name in pd.unique(labels):
        mask = labels == name
        rate = float(alarm[mask].mean())
        rows.append({"label": name, "flows": int(mask.sum()),
                     "alarms": int(alarm[mask].sum()),
                     "rate": rate,
                     "meaning": "false alarm rate" if name == "BENIGN" else "recall"})
    return pd.DataFrame(rows).sort_values("flows", ascending=False).reset_index(drop=True)


def inference_ms_per_1000(predict_fn, X, n_batches=100, batch_size=1000, seed=42):
    """Median time (ms) to score one batch of 1000 flows. predict_fn takes a 2D array."""
    rng = np.random.RandomState(seed)
    starts = rng.randint(0, len(X) - batch_size, size=n_batches)
    predict_fn(X[:batch_size])                      # warm up
    times = []
    for start in starts:
        batch = np.ascontiguousarray(X[start:start + batch_size])
        t0 = time.perf_counter()
        predict_fn(batch)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))
