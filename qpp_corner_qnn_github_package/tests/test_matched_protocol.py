from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from run_phase_schmidt_matched_comparison import (
    average_precision_score, load_data, metrics, normalize_spectrum, select_threshold,
)


def test_average_precision_respects_tied_scores():
    labels = np.array([0, 1, 1, 0])
    scores = np.array([.9, .9, .2, .2])
    assert average_precision_score(labels, scores) == .5
    assert average_precision_score(labels[::-1], scores[::-1]) == .5
    assert average_precision_score(np.array([1, 0]), np.array([.9, .1])) == 1.


def test_exact_threshold_matches_exhaustive_candidates():
    rng = np.random.default_rng(12)
    for _ in range(20):
        labels = rng.integers(0, 2, 30)
        scores = np.round(rng.random(30), 1)
        threshold, f1 = select_threshold(labels, scores)
        brute = [(metrics(labels, scores, value)["f1"], value) for value in np.unique(scores)]
        best_f1 = max(v[0] for v in brute)
        best_threshold = min(v[1] for v in brute if v[0] == best_f1)
        assert f1 == best_f1
        assert threshold == best_threshold


def test_normalization_information_and_vacuum():
    raw = np.array([[8., 2.], [4., 1.], [0., 0.], [1., 1.]])
    mu = normalize_spectrum(raw)
    np.testing.assert_array_equal(mu[0], mu[1])
    np.testing.assert_array_equal(mu[2], [1., 0.])
    np.testing.assert_array_equal(mu[3], [.5, .5])
    np.testing.assert_allclose(mu.sum(1), 1.)


def test_source_image_overlap_is_rejected(tmp_path):
    values = {"feature_names": np.array(["lambda1", "lambda2"])}
    for split in ("train", "val", "test"):
        values[f"X_{split}"] = np.array([[2., 1.], [1., 0.]])
        values[f"y_{split}"] = np.array([1, 0])
        values[f"{split}_image_ids"] = np.array([0, 1])
        values[f"split_{split}_image_ids"] = np.array([0, 1])
    path = tmp_path / "leaky.npz"
    np.savez(path, **values)
    with pytest.raises(ValueError, match="leakage"):
        load_data(path)
