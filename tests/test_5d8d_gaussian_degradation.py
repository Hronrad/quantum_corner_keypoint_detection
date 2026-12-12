from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_5d8d_gaussian_degradation as experiment


def test_dense_protocol_is_fixed_before_results():
    args = experiment.parse_args([])
    assert len(args.sigmas) == 23 and args.sigmas[:21] == [round(i*.01, 2) for i in range(21)]
    assert len(args.training_seeds) == len(args.noise_seeds) == 5
    assert args.epochs == 60 and args.batch_size == 256


def test_gaussian_definition_and_shared_fields():
    image = np.full((400, 400), .5, np.float32)
    a = experiment.noisy_image(image, .02, "test", 1001, 2)
    b = experiment.noisy_image(image, .04, "test", 1001, 2)
    np.testing.assert_allclose(b-.5, 2*(a-.5), atol=1e-7)
    assert np.std(a-image) == pytest.approx(.02, rel=.01)
    np.testing.assert_array_equal(a, experiment.noisy_image(image, .02, "test", 1001, 2))
    assert not np.array_equal(a, experiment.noisy_image(image, .02, "test", 2003, 2))
    np.testing.assert_array_equal(image, experiment.noisy_image(image, 0., "test", 1001, 2))
    c = experiment.noisy_image(image, .9, "test", 1001, 2)
    assert c.min() == 0 and c.max() == 1


@pytest.mark.parametrize("dim", [5, 8])
def test_clipped_control_exact_mapping_and_paired_init(dim):
    normalizer = {"mean": [0]*8, "std": [1]*8, "eps": 1e-8}
    features = np.arange(40).reshape(5,8).astype(np.float32)-10
    q = experiment.inputs(features, f"{dim}d_qnn", normalizer)
    c = experiment.inputs(features, f"{dim}d_mlp_clipped", normalizer)
    m = experiment.inputs(features, f"{dim}d_mlp", normalizer)
    np.testing.assert_array_equal(q, c)
    assert np.max(np.abs(c)) <= np.float32(np.pi) and np.max(np.abs(m)) > 3
    first, second = (experiment.make_model(f"{dim}d_{name}", 17) for name in ("mlp", "mlp_clipped"))
    for a,b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a,b)


def test_aggregation_is_mean_of_seedwise_ratios_not_ratio_of_means():
    rows = []
    for model in experiment.MODELS:
        for seed, clean, noisy in [(17,.8,.4), (29,.4,.4)]:
            for sigma, values in [(0.,[clean]),(.2,[noisy-.05,noisy+.05])]:
                for i, value in enumerate(values):
                    rows.append({"model": model, "seed": seed, "sigma": sigma, "noise_seed": i,
                                 **{m: value for m in experiment.METRICS}})
    result = experiment.aggregate(rows,[0.,.2],[17,29])
    row = next(r for r in result["summary"] if r["model"] == "5d_qnn" and r["sigma"] == .2)
    assert row["f1_retention_mean"] == pytest.approx(.75)
    assert row["f1_retention_mean"] != pytest.approx(.4/.6)
    clean = next(r for r in result["summary"] if r["model"] == "5d_qnn" and r["sigma"] == 0)
    assert clean["f1_retention_mean"] == 1 and clean["f1_retention_std"] == 0
    assert all(r["qnn_minus_mlp_mean"] == pytest.approx(0) for r in result["paired_area_comparisons"])
