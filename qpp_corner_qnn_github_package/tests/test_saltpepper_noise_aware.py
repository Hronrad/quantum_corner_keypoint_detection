from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_qpp_schmidt_gaussian_noise_aware as gaussian
import run_qpp_schmidt_saltpepper_noise_aware as impulse


def test_salt_pepper_identity_endpoints_and_no_mutation():
    image = np.full((256, 256), .5, np.float32)
    np.testing.assert_array_equal(impulse.noisy_image(image, 0., "test", 1001, 7), image)
    full = impulse.noisy_image(image, 1., "test", 1001, 7)
    assert set(np.unique(full)) == {0., 1.}
    assert .49 < full.mean() < .51
    np.testing.assert_array_equal(image, np.full_like(image, .5))


def test_noise_probabilities_nested_masks_and_reproducibility():
    image = np.full((512, 512), .5, np.float32)
    a = impulse.noisy_image(image, .1, "test", 1001, 7)
    b = impulse.noisy_image(image, .2, "test", 1001, 7)
    np.testing.assert_array_equal(a[a != .5], b[a != .5])
    assert abs(np.mean(a == 0.) - .05) < .003
    assert abs(np.mean(a == 1.) - .05) < .003
    np.testing.assert_array_equal(a, impulse.noisy_image(image, .1, "test", 1001, 7))
    assert not np.array_equal(a, impulse.noisy_image(image, .1, "val", 1001, 7))
    assert not np.array_equal(a, impulse.noisy_image(image, .1, "test", 2003, 7))


@pytest.mark.parametrize("p", [-.01, 1.01, np.nan, np.inf])
def test_invalid_probability_rejected(p):
    with pytest.raises(ValueError):
        impulse.noisy_image(np.zeros((2, 2)), p, "test", 1, 1)


def test_shared_training_and_frozen_reference_configuration():
    assert impulse.train_one is gaussian.train_one
    assert impulse.build_model is gaussian.build_model
    assert impulse.training_schedule is gaussian.training_schedule
    args = impulse.parse_args([])
    for key in ("epochs", "batch_size", "learning_rate", "training_seeds", "noise_seeds", "train_noise_views"):
        assert getattr(args, key) == args.reference[key]
    assert args.train_probabilities == args.reference["train_sigmas"]
    assert args.test_probabilities == args.reference["test_sigmas"]


def test_clean_feature_extraction_unchanged():
    data, images, _, _ = gaussian.load_dataset(gaussian.ROOT / "data/feature_dataset_extended.npz", True)
    for split, values in data.items():
        spectrum = impulse.extract_spectrum(images, values["ids"], values["centers"], 0., split, 0)
        np.testing.assert_allclose(spectrum, values["spectrum"], rtol=1e-6, atol=1e-6)


def test_summary_schema_uses_p_not_sigma():
    rows = []
    for seed, values in ((17, [.2, .4, .6]), (29, [.6, .8, 1.])):
        for value in values:
            rows.append({"model": "phase_16p", "regime": "clean", "threshold_policy": "clean_val",
                         "p": .1, "seed": seed, **{k: value for k in ("f1", "pr_auc", "precision", "recall", "accuracy")}})
    summary = impulse.summarize(rows)[0]
    assert "sigma" not in summary and summary["p"] == .1
    assert summary["f1_mean"] == pytest.approx(.6)
    assert summary["f1_std"] == pytest.approx(np.std([.4, .8], ddof=1))
