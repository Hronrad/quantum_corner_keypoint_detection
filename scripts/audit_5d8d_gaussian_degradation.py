"""Replay checkpoints, thresholds, cached noise features and all reported metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import run_5d8d_gaussian_degradation as ex


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = read(directory/"protocol.json")
    results = read(directory/"results.json")
    training = read(directory/"training_summary.json")
    assert protocol["status"] == "complete"
    assert ex.sha256(Path(protocol["data_path"])) == protocol["data_sha256"]
    for relpath, digest in protocol["source_sha256"].items():
        assert ex.sha256(ex.ROOT/relpath) == digest, relpath
    assert ex.sha256(directory/"test_feature_cache.npz") == protocol["feature_cache_sha256"]
    data, images, splits, normalizer = ex.load_dataset(Path(protocol["data_path"]), protocol["smoke"])
    assert splits == protocol["splits"] and normalizer == protocol["normalizer"]
    with np.load(directory/"test_feature_cache.npz", allow_pickle=False) as payload:
        bank, labels = payload["features"].copy(), payload["labels"].copy()
        sigmas, noise_seeds = payload["sigmas"].copy(), payload["noise_seeds"].copy()
        np.testing.assert_array_equal(labels, data["test"]["labels"])
        np.testing.assert_array_equal(payload["image_ids"], data["test"]["ids"])
        np.testing.assert_array_equal(payload["centers"], data["test"]["centers"])
    expected = [(0.,0)] + [(s,n) for s in protocol["sigmas"] if s > 0 for n in protocol["noise_seeds"]]
    assert list(zip(sigmas.tolist(), noise_seeds.tolist())) == expected
    assert len(bank) == len(expected)
    np.testing.assert_array_equal(bank[0], data["test"]["features"])
    checked_views = sorted({1, len(bank)//2, len(bank)-1})
    for index in checked_views:
        features = ex.gaussian_features(images, data["test"]["ids"], data["test"]["centers"], float(sigmas[index]), int(noise_seeds[index]))
        np.testing.assert_array_equal(features, bank[index])
    del images
    expected_runs = len(ex.MODELS)*len(protocol["training_seeds"])
    assert len(training) == expected_runs == protocol["completed_trainings"]
    assert len({r["steps"] for r in training}) == 1
    assert training[0]["steps"] == protocol["epochs"] * int(np.ceil(len(data["train"]["labels"])/protocol["batch_size"]))
    replayed, raw, max_error = 0, [], 0.
    for info in training:
        model_id, seed = info["model"], info["seed"]
        run_dir = directory/"runs"/f"seed_{seed}"/model_id
        assert ex.sha256(run_dir/"best_model.pt") == info["checkpoint_sha256"]
        model = ex.make_model(model_id, seed)
        model.load_state_dict(torch.load(run_dir/"best_model.pt", map_location="cpu", weights_only=False)["state_dict"])
        _, val_scores = ex.predict(model, ex.inputs(data["val"]["features"], model_id, normalizer))
        threshold, val_f1 = ex.select_threshold(data["val"]["labels"], val_scores)
        assert threshold == info["threshold"] and val_f1 == info["validation_f1"]
        assert ex.average_precision_score(data["val"]["labels"], val_scores) == info["validation_ap"]
        with np.load(run_dir/"validation_predictions.npz", allow_pickle=False) as payload:
            np.testing.assert_array_equal(val_scores, payload["scores"])
            np.testing.assert_array_equal(data["val"]["labels"], payload["labels"])
        history = read(run_dir/"history.json")
        choices = [r for r in history if "val_ap" in r]
        best = min(choices, key=lambda r: (-r["val_ap"], r["val_loss"]))
        assert best["epoch"] == info["best_epoch"]
        with np.load(run_dir/"test_predictions.npz", allow_pickle=False) as payload:
            scores_all = payload["scores"].copy()
            np.testing.assert_array_equal(payload["labels"], labels)
            np.testing.assert_array_equal(payload["sigmas"], sigmas)
            np.testing.assert_array_equal(payload["noise_seeds"], noise_seeds)
        for index, (features, (sigma, noise_seed)) in enumerate(zip(bank, expected)):
            _, replay = ex.predict(model, ex.inputs(features, model_id, normalizer))
            max_error = max(max_error, float(np.max(np.abs(replay-scores_all[index]))))
            np.testing.assert_array_equal(replay, scores_all[index])
            raw.append({"model": model_id, "seed": seed, "sigma": sigma, "noise_seed": noise_seed,
                        "threshold": threshold, **ex.metrics(labels, replay, threshold)})
        replayed += 1
        print(f"Audited {replayed}/{expected_runs}: {model_id}/seed{seed}", flush=True)
    assert len(raw) == protocol["metric_rows"]
    assert ex.aggregate(raw, protocol["sigmas"], protocol["training_seeds"]) == results
    result = {"status": "passed", "replayed_checkpoints": replayed, "verified_metric_rows": len(raw),
              "maximum_prediction_replay_error": max_error, "reextracted_noise_views": len(checked_views),
              "results_sha256": ex.sha256(directory/"results.json"),
              "protocol_sha256": ex.sha256(directory/"protocol.json"),
              "auditor_sha256": ex.sha256(Path(__file__)), "equal_optimizer_steps": training[0]["steps"]}
    ex.write_json(directory/"audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ex.ROOT/"outputs/qnn_5d8d_gaussian_degradation")
    audit(parser.parse_args().run_dir)
