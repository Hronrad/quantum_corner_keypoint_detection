"""Independent checks of noise definitions, cohort aggregation and paired bootstrap."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_multiscale_few_corruptions as exp
import summarize_multiscale_few_corruptions as summary


def test_schedule_and_anchors():
    seeds = (1001, 2003, 3001)
    views = exp.schedule(seeds)
    assert len(views) == len(set(views)) == 121
    assert sum(v[:2] in exp.ANCHORS for v in views) == 5
    for kind, grid in exp.LEVELS.items():
        assert np.all(np.diff(grid) > 0)
        idx = summary.indices(views, kind)
        assert len(idx) == len(grid) == 13 and idx[0] == [0]
        assert all(len(ix) == (1 if kind == "blur" else 3) for ix in idx[1:])


@pytest.mark.parametrize("kind", exp.LEVELS)
def test_image_perturbation(kind):
    image = np.random.default_rng(11).random((64, 64)).astype(np.float32)
    saved = image.copy()
    level = exp.LEVELS[kind][3]
    np.testing.assert_array_equal(exp.corrupt(image, kind, 0., 10, 0), saved)
    result = exp.corrupt(image, kind, level, 10, 0)
    np.testing.assert_array_equal(image, saved)
    np.testing.assert_array_equal(result, exp.corrupt(saved, kind, level, 10, 0))
    assert result.dtype == np.float32 and 0 <= result.min() < result.max() <= 1
    assert np.array_equal(result, exp.corrupt(saved, kind, level, 11, 0)) == (kind == "blur")


def test_shot_and_speckle_variances():
    for v in (.2, .5):
        image = np.full((400, 400), v, np.float32)
        for kind, variance in (("shot", v*.1**2), ("speckle", v**2*.1**2)):
            sample = exp.corrupt(image, kind, .1, 1001, 17)
            assert sample.mean() == pytest.approx(v, abs=.001)
            assert sample.var() == pytest.approx(variance, rel=.03)


def test_paired_image_bootstrap_and_irregular_grid():
    # Straight lines have an exact normalized integral even on an irregular grid.
    for levels in exp.LEVELS.values():
        f = 1 - np.array(levels)/levels[-1]
        assert summary.curve_mean(f, levels) == pytest.approx(.5)
    views = exp.schedule([1001, 2003, 3001])
    keys = [(16, n) for n in ("single_full", "full", "mlp_full", "spectral", "side_only")]
    den = np.full((len(views), 5, 10), 10.)
    top = den.copy()
    top[:, 0] = 8.
    rows = summary.image_bootstrap(views, keys, top, den, draws=27)
    assert len(rows) == 16
    for row in rows:
        expected = .2 if row["reference"] == "single_full" else 0.
        np.testing.assert_allclose([row["lower"], row["upper"]], expected, atol=1e-12)
