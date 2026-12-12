from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from train_multiscale_few import cohorts
from eval_multiscale_few import views
from run_multiscale_psqr import test_views as reference_views
from summarize_multiscale_few import summarize, NAMES


def test_groups_by_image_preserve_original_first_fifth():
    ids = np.repeat(np.arange(180), 25)
    groups = cohorts(ids)
    assert len(groups) == 5
    assert all(len(g) == 36 for g in groups)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.unique(ids))
    expected = np.sort(np.random.default_rng(731).permutation(np.unique(ids))[:36])
    np.testing.assert_array_equal(groups[0], expected)


def test_all_anchors_in_sweep():
    anchors = reference_views([1001, 2003, 3001])
    schedule = views({"views": anchors})
    assert len(set(schedule)) == len(schedule) == 97
    assert set(anchors) <= set(schedule)
    assert schedule.count(("clean", 0)) == 1


def test_summarize_keeps_training_subsets_and_seeds_distinct(monkeypatch):
    data = np.zeros((1, 3, 5, 5, 2))
    data[0, 1, :, :, 0] = np.arange(5)[:, None] / 10
    data[0, 2, :, :, 0] = .15
    files = {}
    def capture(path, rows):
        files[path.name] = rows
    monkeypatch.setattr("summarize_multiscale_few.base.write_csv", capture)
    summarize(["clean"], [(16, name) for name in NAMES], data, Path("."))
    top = files["ranking.csv"][0]
    assert top["model"] == "full"
    np.testing.assert_allclose([top["f1"], top["new_groups_f1"]], [.2, .25])
    assert files["paired.csv"][1]["wins"] == 3
