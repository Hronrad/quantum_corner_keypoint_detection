"""Dependency-light equivalents of the archived sklearn binary metrics."""
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(labels, scores, threshold):
    y = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    positive = scores >= threshold
    tp = int(np.sum(positive & (y == 1)))
    fp = int(np.sum(positive & (y == 0)))
    fn = int(np.sum(~positive & (y == 1)))
    order = np.argsort(-scores, kind="mergesort")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(y)-1]
    ranked_tp = np.cumsum(y[order])[ends]
    recalls = ranked_tp / np.sum(y)
    ap = np.sum(np.diff(np.r_[0., recalls])*ranked_tp/(ends+1))
    return {"f1": 2*tp/max(2*tp+fp+fn, 1), "precision": tp/max(tp+fp, 1),
            "recall": tp/max(tp+fn, 1), "pr_auc": float(ap), "tp": tp, "fp": fp, "fn": fn,
            "tn": int(len(y)-tp-fp-fn)}


def threshold_by_f1(labels, scores):
    """Old rule: unique scores plus {0,.5,1}; ascending, strict improvement."""
    y = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    candidates = np.unique(np.r_[0., .5, 1., scores])
    best_threshold, best_f1 = .5, -1.
    for threshold in candidates:
        positive = scores >= threshold
        tp = np.sum(positive & (y == 1))
        f1 = float(2*tp/max(np.sum(positive)+np.sum(y), 1))
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold
