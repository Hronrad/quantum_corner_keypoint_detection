"""Replace only image noise in the frozen Gaussian QPP noise-aware protocol.

Model construction, initialization, optimization, validation and metrics are
imported unchanged. Hyperparameters come from the completed reference protocol.
Salt-and-pepper p is a corruption probability, NOT a Gaussian standard deviation.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import run_qpp_schmidt_gaussian_noise_aware as shared
from run_qpp_schmidt_gaussian_noise_aware import (
    ROOT, MODELS, REGIMES, SPLIT_CODES, build_model, load_dataset,
    training_schedule, train_one, predict, transform, sha256, write_json, write_csv,
    metrics, extract_patches, extract_extended_structure_tensor_features,
)

PRESERVED_FIELDS = (
    "data_path", "data_sha256", "training_seeds", "noise_seeds", "train_noise_views",
    "epochs", "batch_size", "learning_rate", "optimizer", "loss", "cpu_threads",
    "device", "splits", "normalizer", "models", "validation", "main_curves",
    "no_test_selection", "metric_pr_auc", "aggregation",
)


def noisy_image(image, p, split, noise_seed, image_id):
    """iid impulse noise: p/2 to zero, p/2 to one, otherwise unchanged.

    Two fixed uniform fields couple strengths: corruption masks are nested as p
    increases and each corrupted pixel retains its salt/pepper polarity.
    """
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Corruption probability p must be finite and in [0, 1]")
    image = np.asarray(image, np.float32)
    output = image.copy()
    if p == 0:
        return output
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_CODES[split], noise_seed, image_id]))
    corrupt = rng.random(image.shape) < p
    salt = rng.random(image.shape) < .5
    output[corrupt] = salt[corrupt].astype(np.float32)
    return output


def extract_spectrum(images, ids, centers, p, split, noise_seed):
    patches = np.empty((len(ids), 9, 9), np.float32)
    for image_id in np.unique(ids):
        positions = np.flatnonzero(ids == image_id)
        image = noisy_image(images[image_id], p, split, noise_seed, int(image_id))
        patches[positions] = extract_patches(image, centers[positions], 9)
    features = extract_extended_structure_tensor_features(patches)
    return np.maximum(features[:, [5, 6]], 0.).astype(np.float32)


def prepare_banks(data, images, args):
    banks, metadata = {}, {}
    for split in ("train", "val", "test"):
        specs = [(0., 0)]
        if split == "train":
            specs += [(p, 41001 + v) for p in args.train_probabilities for v in range(args.train_noise_views)]
        elif split == "val":
            specs += [(p, 52001) for p in args.train_probabilities]
        else:
            specs += [(p, seed) for p in args.test_probabilities if p > 0 for seed in args.noise_seeds]
        values = [data[split]["spectrum"]]
        for index, (p, seed) in enumerate(specs[1:], 1):
            values.append(extract_spectrum(images, data[split]["ids"], data[split]["centers"], p, split, seed))
            if index % 6 == 0 or index == len(specs) - 1:
                print(f"Feature cache {split}: {index}/{len(specs)-1} noisy views", flush=True)
        banks[split] = np.stack(values)
        metadata[split] = [{"p": float(p), "noise_seed": int(seed)} for p, seed in specs]
    return banks, metadata


def rename_level(rows, old, new):
    # Schema adapter only; shared statistics are identical to the Gaussian run.
    return [{**{k: v for k, v in row.items() if k != old}, new: row[old]} for row in rows]


def summarize(rows):
    return rename_level(shared.summarize(rename_level(rows, "p", "sigma")), "sigma", "p")


def paired_gains(rows):
    return rename_level(shared.paired_gains(rename_level(rows, "p", "sigma")), "sigma", "p")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "outputs/qpp_schmidt_gaussian_noise_aware")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/qpp_schmidt_saltpepper_noise_aware")
    parser.add_argument("--smoke", action="store_true", help="Independent implementation check, not a scientific run")
    args = parser.parse_args(argv)
    args.reference = json.loads((args.reference_dir / "protocol.json").read_text(encoding="utf-8"))
    if args.reference["status"] != "complete" or args.reference["smoke"]:
        parser.error("Reference must be a completed, non-smoke Gaussian experiment")
    for field in ("training_seeds", "noise_seeds", "train_noise_views", "epochs", "batch_size", "learning_rate"):
        setattr(args, field, args.reference[field])
    args.data_path = Path(args.reference["data_path"])
    args.train_probabilities = args.reference["train_sigmas"]
    args.test_probabilities = args.reference["test_sigmas"]
    if not all(np.isfinite(p) and 0 < p <= 1 for p in args.train_probabilities):
        parser.error("Reference training levels cannot be used as probabilities")
    if not all(np.isfinite(p) and 0 <= p <= 1 for p in args.test_probabilities):
        parser.error("Reference test levels cannot be used as probabilities")
    if args.smoke:
        args.output_dir = args.output_dir.with_name(args.output_dir.name + "_smoke")
        args.training_seeds = args.training_seeds[:1]
        args.noise_seeds = args.noise_seeds[:1]
        args.train_probabilities = [.02, .08]
        args.test_probabilities = [0., .04, .15]
        args.train_noise_views = 2
        args.epochs = 2
    return args


def run(args):
    started = time.perf_counter()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Refusing a nonempty output directory; choose a new --output-dir")
    reference = args.reference
    assert sha256(args.data_path) == reference["data_sha256"]
    for source, digest in reference["source_sha256"].items():
        assert sha256(ROOT / source) == digest, f"Reference source changed: {source}"
    for name, version in (("python", platform.python_version()), ("numpy", np.__version__), ("torch", torch.__version__)):
        assert version == reference[name], f"Runtime differs from reference: {name}"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, images, audit, normalizer = load_dataset(args.data_path, args.smoke)
    if not args.smoke:
        assert audit == reference["splits"] and normalizer == reference["normalizer"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {k: reference[k] for k in PRESERVED_FIELDS}
    protocol.update({
        "status": "preparing", "smoke": args.smoke, "noise_kind": "salt_and_pepper",
        "training_seeds": args.training_seeds, "noise_seeds": args.noise_seeds,
        "train_probabilities": args.train_probabilities, "test_probabilities": args.test_probabilities,
        "train_noise_views": args.train_noise_views, "epochs": args.epochs,
        "splits": audit, "normalizer": normalizer,
        "noise": "Per full-image pixel: p/2 set to 0, p/2 set to 1, 1-p unchanged; before 9x9 patch extraction",
        "noise_coupling": "Fixed independent uniform corruption and polarity fields per split/noise_seed/image_id; nested masks across p",
        "train_mixture": "per image per epoch: P(clean)=0.5; otherwise uniform p and cached independent view; one view per original patch per epoch",
        "thresholds": reference["thresholds"].replace("sigma", "p"),
        "reference_dir": str(args.reference_dir.resolve()),
        "reference_protocol_sha256": sha256(args.reference_dir / "protocol.json"),
        "preserved_protocol_fields": list(PRESERVED_FIELDS),
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "source_sha256": {**reference["source_sha256"], str(Path(__file__).relative_to(ROOT)): sha256(__file__)},
    })
    write_json(args.output_dir / "protocol.json", protocol)
    banks, bank_metadata = prepare_banks(data, images, args)
    del images
    cache_arrays = {f"{s}_{k}": v for s, parts in data.items() for k, v in parts.items()}
    cache_arrays.update({f"{s}_bank": v for s, v in banks.items()})
    np.savez_compressed(args.output_dir / "feature_cache.npz", **cache_arrays)
    write_json(args.output_dir / "feature_cache_metadata.json", bank_metadata)
    protocol.update(status="training", feature_cache_sha256=sha256(args.output_dir / "feature_cache.npz"))
    write_json(args.output_dir / "protocol.json", protocol)
    training = []
    for seed in args.training_seeds:
        schedule, image_ids, image_choices = training_schedule(data["train"]["ids"], seed, args.epochs, len(banks["train"]))
        np.savez_compressed(args.output_dir / f"augmentation_schedule_seed_{seed}.npz", image_ids=image_ids, view_by_epoch_image=image_choices)
        if not args.smoke:
            with np.load(args.reference_dir / f"augmentation_schedule_seed_{seed}.npz", allow_pickle=False) as original:
                np.testing.assert_array_equal(image_ids, original["image_ids"])
                np.testing.assert_array_equal(image_choices, original["view_by_epoch_image"])
        for model_id in MODELS:
            for regime in REGIMES:
                print(f"Training {len(training)+1}/{len(args.training_seeds)*6}: {model_id}, {regime}, seed {seed}", flush=True)
                run_dir = args.output_dir / "runs" / f"seed_{seed}" / f"{model_id}_{regime}"
                training.append(train_one(model_id, regime, seed, data, banks, normalizer, schedule, args, run_dir))
    write_json(args.output_dir / "training_summary.json", training)
    protocol["status"] = "all_training_finished_before_test"
    write_json(args.output_dir / "protocol.json", protocol)
    print("All model selection complete. Starting held-out test sweep.", flush=True)
    rows, checkpoints = [], []
    for info in training:
        model_id, regime, seed = info["model"], info["regime"], info["seed"]
        run_dir = args.output_dir / "runs" / f"seed_{seed}" / f"{model_id}_{regime}"
        checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
        model = build_model(model_id, seed)
        model.load_state_dict(checkpoint["state_dict"])
        scores_all = []
        for spectrum, spec in zip(banks["test"], bank_metadata["test"]):
            _, scores = predict(model, transform(spectrum, model_id, normalizer))
            scores_all.append(scores)
            for policy, threshold in info["thresholds"].items():
                rows.append({"model": model_id, "regime": regime, "seed": seed,
                             "p": spec["p"], "noise_seed": spec["noise_seed"],
                             "threshold_policy": policy, "threshold": threshold, "parameters": info["parameters"],
                             "main": policy == info["main_threshold_policy"],
                             **metrics(data["test"]["labels"], scores, threshold)})
        np.savez_compressed(run_dir / "test_predictions.npz", scores=np.stack(scores_all), labels=data["test"]["labels"],
                            probabilities=np.array([s["p"] for s in bank_metadata["test"]]),
                            noise_seeds=np.array([s["noise_seed"] for s in bank_metadata["test"]]))
        checkpoints.append({"path": str((run_dir / "best_model.pt").relative_to(args.output_dir)), "sha256": sha256(run_dir / "best_model.pt")})
    summary, gains = summarize(rows), paired_gains(rows)
    write_json(args.output_dir / "results.json", {"raw": rows, "summary": summary, "paired_gains": gains})
    for name, values in (("raw_results", rows), ("summary", summary), ("paired_gains", gains)):
        write_csv(args.output_dir / f"{name}.csv", values)
    write_json(args.output_dir / "checkpoint_manifest.json", checkpoints)
    protocol.update(status="complete", elapsed_seconds=time.perf_counter()-started, completed_trainings=len(training))
    write_json(args.output_dir / "protocol.json", protocol)
    print(f"Complete: {len(training)} trainings, {len(rows)} metric rows, {protocol['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    run(parse_args())
