"""Replay saved checkpoints and independently validate the completed experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import run_5d8d_saltpepper_noise_aware as run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = read(directory/"protocol.json")
    assert protocol["status"] == "complete"
    assert run.sha256(Path(protocol["data_path"])) == protocol["data_sha256"]
    for source, expected in protocol["source_sha256"].items():
        assert run.sha256(run.ROOT/source) == expected, source
    assert run.sha256(directory/"feature_cache.npz") == protocol["feature_cache_sha256"]
    cache = dict(np.load(directory/"feature_cache.npz", allow_pickle=False))
    metadata = read(directory/"feature_cache_metadata.json")
    training = read(directory/"training_summary.json")
    results = read(directory/"results.json")
    assert len(training) == len(protocol["training_seeds"])*8 == protocol["completed_trainings"]
    assert len(results["raw"]) == len(training)*len(metadata["test"])*2
    train_features = cache["train_features"].astype(float)
    np.testing.assert_array_equal(train_features.mean(0), protocol["normalizer"]["mean"])
    np.testing.assert_array_equal(train_features.std(0), protocol["normalizer"]["std"])
    assert not (set(cache["train_ids"]) & set(cache["val_ids"]) or set(cache["train_ids"]) & set(cache["test_ids"]) or set(cache["val_ids"]) & set(cache["test_ids"]))
    steps = int(np.ceil(len(cache["train_labels"])/protocol["batch_size"]))*protocol["epochs"]
    assert {info["steps"] for info in training} == {steps}
    assert {info["train_samples"] for info in training} == {len(cache["train_labels"])}
    for seed in protocol["training_seeds"]:
        _, ids, choices = run.training_schedule(cache["train_ids"], seed, protocol["epochs"], len(cache["train_bank"]))
        with np.load(directory/f"augmentation_schedule_seed_{seed}.npz") as schedule:
            np.testing.assert_array_equal(schedule["image_ids"], ids)
            np.testing.assert_array_equal(schedule["view_by_epoch_image"], choices)
        for model in run.MODELS:
            assert len({i["initial_parameters_sha256"] for i in training if i["seed"] == seed and i["model"] == model}) == 1
    raw_index = {(r["model"],r["regime"],r["seed"],r["p"],r["noise_seed"],r["threshold_policy"]): r for r in results["raw"]}
    assert len(raw_index) == len(results["raw"])
    maximum_prediction_error, metric_count = 0., 0
    for info in training:
        model_id, regime, seed = info["model"], info["regime"], info["seed"]
        folder = directory/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
        assert run.sha256(folder/"best_model.pt") == info["checkpoint_sha256"]
        model = run.build_model(model_id, seed)
        checkpoint = torch.load(folder/"best_model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        assert sum(p.numel() for p in model.parameters()) == info["parameters"]
        history = [r for r in read(folder/"history.json") if r["val_ap"] is not None]
        selected = sorted(history, key=lambda r: (-r["val_ap"],r["val_loss"]))[0]
        assert selected["epoch"] == info["best_epoch"]
        val_bank = run.transform(cache["val_bank"], model_id, protocol["normalizer"])
        _, clean, _, mixed, mixed_y = run.validation_scores(model, val_bank, cache["val_labels"])
        with np.load(folder/"validation_predictions.npz") as saved:
            np.testing.assert_array_equal(clean, saved["clean_scores"])
            np.testing.assert_array_equal(mixed, saved["mixed_scores"])
        assert run.select_threshold(cache["val_labels"], clean)[0] == info["thresholds"]["clean_val"]
        assert run.select_threshold(mixed_y, mixed)[0] == info["thresholds"]["mixed_val"]
        with np.load(folder/"test_predictions.npz") as saved:
            np.testing.assert_array_equal(saved["labels"], cache["test_labels"])
            np.testing.assert_array_equal(saved["probabilities"], [s["p"] for s in metadata["test"]])
            np.testing.assert_array_equal(saved["noise_seeds"], [s["noise_seed"] for s in metadata["test"]])
            for idx, (features, spec) in enumerate(zip(cache["test_bank"], metadata["test"])):
                _, scores = run.predict(model, run.transform(features, model_id, protocol["normalizer"]))
                maximum_prediction_error = max(maximum_prediction_error, float(np.max(np.abs(scores-saved["scores"][idx]))))
                np.testing.assert_array_equal(scores, saved["scores"][idx])
                for policy, threshold in info["thresholds"].items():
                    row = raw_index[model_id,regime,seed,spec["p"],spec["noise_seed"],policy]
                    assert row["threshold"] == threshold
                    assert row["main"] == (policy == info["main_threshold_policy"])
                    values = run.metrics(cache["test_labels"], scores, threshold)
                    for key, value in values.items():
                        assert value == row[key], (model_id, regime, seed, key)
                    metric_count += 1
        print(f"Replayed {model_id}/{regime}/seed{seed}", flush=True)
    assert run.summarize(results["raw"]) == results["summary"]
    assert run.paired_gains(results["raw"]) == results["paired_gains"]
    output = {
        "status": "passed", "smoke": protocol["smoke"], "replayed_checkpoints": len(training),
        "verified_metric_rows": metric_count, "maximum_prediction_replay_error": maximum_prediction_error,
        "equal_optimizer_steps": steps, "equal_train_samples": len(cache["train_labels"]),
        "checks": ["source/data/cache/checkpoint hashes", "image-disjoint splits", "clean-train-only normalization",
                   "paired clean/aware initialization", "paired per-image augmentation schedules", "validation-only checkpoint selection",
                   "validation-only frozen thresholds", "exact saved-validation and held-out test prediction replay",
                   "all raw confusion matrices and metrics", "noise-then-training-seed aggregation", "paired adaptation gains"],
        "protocol_sha256": run.sha256(directory/"protocol.json"), "results_sha256": run.sha256(directory/"results.json"),
    }
    run.write_json(directory/"audit.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=run.ROOT/"outputs/qnn_5d8d_saltpepper_noise_aware")
    audit(parser.parse_args().run_dir)
