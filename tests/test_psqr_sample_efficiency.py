"""Sanity checks for the paired, fixed-budget sample efficiency protocol."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import summarize_psqr_sample_efficiency as stats

exp = stats.exp


def test_nested_training_images():
    ids = np.arange(180)
    subsets = exp.nested_subsets(np.repeat(ids, 25))
    original = np.random.default_rng(731).permutation(ids).reshape(5, 36)
    np.testing.assert_array_equal(subsets[20], np.sort(original, axis=1))
    np.testing.assert_array_equal(subsets[100], [ids])
    for p, groups in subsets.items():
        assert len(groups) == (1 if p == 100 else 5)
        assert all(len(set(x)) == p*180//100 for x in groups)
        if p <= 20:
            assert len(np.unique(groups)) == np.size(groups)
    for g in range(5):
        path = [set(groups[g % len(groups)]) for groups in subsets.values()]
        assert all(a < b for a, b in zip(path, path[1:]))


@pytest.mark.parametrize("p", exp.RATIOS)
def test_fixed_batches_and_snapshots(p):
    ids = np.arange(4500*p//100)
    schedule = exp.batches(ids, 17, exp.STEPS[-1])
    assert schedule.shape == (1200, 225)
    for step in exp.STEPS:
        batches = schedule[:step]
        np.testing.assert_array_equal(batches, exp.batches(ids, 17, step))
        passes = batches.reshape(-1, len(ids))
        assert np.all(np.sort(passes, axis=1) == ids)


def test_integrate_noise_repeats():
    views = stats.ev.test_schedule([1001, 2003, 3001])
    assert len(views) == len(set(views)) == 211
    weights = stats.integration_weights(views)
    severity = np.array([v[1] for v in views])
    np.testing.assert_allclose(weights @ severity,
                               [exp.LEVELS[k][-1]/2 for k in stats.KINDS[:-1]] + [0.])
    for i, kind in enumerate(stats.KINDS[:-1]):
        for level in exp.LEVELS[kind][1:]:
            w = weights[i, [v[:2] == (kind, level) for v in views]]
            assert np.all(w == w[0]) and w[0] > 0


def test_image_bootstrap_uses_paired_counts():
    denominator = np.full((3, 2, 8), 10.)
    top = np.tile(np.arange(8, dtype=float), (3, 2, 1))
    top[:, 0] += 2
    draws = stats.bootstrap(np.array([[.25, .25, .5]]), top, denominator, 100)
    assert draws.shape == (1, 2, 100) and np.std(draws[0, 0]) > 0
    np.testing.assert_allclose(draws[0, 0] - draws[0, 1], .2)


def test_all_crossings():
    xs = [5, 10, 20]
    assert not stats.crossings(xs, [1, 2, 3])
    assert stats.crossings(xs, [1, 0, -1]) == [
        dict(left=10, right=10, estimate=10, direction="tie")]
    assert stats.crossings(xs, [-1, 1, -3]) == [
        dict(left=5, right=10, estimate=7.5, direction="MLP to PSQR"),
        dict(left=10, right=20, estimate=12.5, direction="PSQR to MLP")]
