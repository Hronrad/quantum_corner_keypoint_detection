"""Matched-data clean/noise-aware experiment: 5D/8D QNN and same-feature MLP.

Fresh models use all 4500 training patches, identical image splits, minibatch
orders, augmentation schedules, optimizer steps and validation rules. Never
select models or thresholds on test results. Does not overwrite archived runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from qnn_5d8d_torch import build_model
from qcd_data.features import EXTENDED_STRUCTURE_TENSOR_FEATURE_NAMES, extract_extended_structure_tensor_features
from qcd_data.synthetic import extract_patches
from run_qpp_schmidt_saltpepper_noise_aware import noisy_image, summarize
from run_qpp_schmidt_gaussian_noise_aware import training_schedule, mean_sd
from run_phase_schmidt_matched_comparison import average_precision_score, metrics, select_threshold, sha256, write_json, write_csv

MODELS = ("5d_qnn", "5d_mlp", "8d_qnn", "8d_mlp")
REGIMES = ("clean", "noise_aware")
FIVE_COLUMNS = [0, 1, 5, 6, 7]
ALIGNED_DATA = ROOT/"outputs/runs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison_data/feature_dataset_8d.npz"


def extract_features(images, ids, centers, p, split, noise_seed):
    patches = np.empty((len(ids), 9, 9), np.float32)
    for image_id in np.unique(ids):
        positions = np.flatnonzero(ids == image_id)
        image = noisy_image(images[image_id], p, split, noise_seed, int(image_id))
        patches[positions] = extract_patches(image, centers[positions], 9)
    return extract_extended_structure_tensor_features(patches)


def load_dataset(path, smoke=False):
    data, audit, seen = {}, {}, []
    with np.load(path, allow_pickle=False) as payload:
        assert payload["feature_names"].tolist() == EXTENDED_STRUCTURE_TENSOR_FEATURE_NAMES
        images = payload["images"].copy()
        for split in ("train", "val", "test"):
            ids = payload[f"{split}_image_ids"].astype(np.int64)
            unique = set(ids.tolist())
            assert not any(unique & other for other in seen), "Image leakage"
            assert unique == set(payload[f"split_{split}_image_ids"].tolist())
            seen.append(unique)
            selected = np.flatnonzero(np.isin(ids, sorted(unique)[:8])) if smoke else np.arange(len(ids))
            values = {
                "ids": ids[selected], "centers": payload[f"{split}_centers"][selected].astype(np.float32),
                "labels": payload[f"y_{split}"][selected].astype(np.int64),
                "features": payload[f"X_{split}"][selected].astype(np.float32),
            }
            reproduced = extract_features(images, values["ids"], values["centers"], 0., split, 0)
            np.testing.assert_allclose(reproduced, values["features"], rtol=1e-6, atol=1e-6)
            assert set(values["labels"].tolist()) == {0, 1}
            assert np.isfinite(values["features"]).all()
            data[split] = values
            audit[split] = {
                "samples": len(selected), "images": len(set(values["ids"].tolist())),
                "positive_samples": int(values["labels"].sum()),
                "positive_fraction": float(values["labels"].mean()),
                "clean_reextraction_max_error": float(np.max(np.abs(reproduced-values["features"]))),
                "ids_sha256": hashlib.sha256(values["ids"].tobytes()).hexdigest(),
            }
    train = data["train"]["features"].astype(np.float64)
    normalizer = {"mean": train.mean(0).tolist(), "std": train.std(0).tolist(), "eps": 1e-8}
    return data, images, audit, normalizer


def transform(features, model_id, normalizer):
    z = (np.asarray(features, np.float64)-np.array(normalizer["mean"])) / (np.array(normalizer["std"])+normalizer["eps"])
    if model_id.startswith("5d"):
        z = z[..., FIVE_COLUMNS]
    if model_id.endswith("qnn"):
        z = np.clip(z, -3., 3.) * (np.pi/3.)
    return z.astype(np.float32)


def prepare_banks(data, images, args):
    banks, metadata = {}, {}
    for split in ("train", "val", "test"):
        specs = [(0., 0)]
        if split == "train":
            specs += [(p, 41001+v) for p in args.train_probabilities for v in range(args.train_noise_views)]
        elif split == "val":
            specs += [(p, 52001) for p in args.train_probabilities]
        else:
            specs += [(p, seed) for p in args.test_probabilities if p > 0 for seed in args.noise_seeds]
        values = [data[split]["features"]]
        for index, (p, seed) in enumerate(specs[1:], 1):
            values.append(extract_features(images, data[split]["ids"], data[split]["centers"], p, split, seed))
            if index % 6 == 0 or index == len(specs)-1:
                print(f"Feature cache {split}: {index}/{len(specs)-1}", flush=True)
        banks[split] = np.stack(values)
        metadata[split] = [{"p": p, "noise_seed": seed} for p, seed in specs]
    return banks, metadata


def predict(model, values, batch_size=1024):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.as_tensor(values[start:start+batch_size], dtype=torch.float32))
                            for start in range(0, len(values), batch_size)])
    return logits, torch.sigmoid(logits.double()).numpy()


def validation_scores(model, val_bank, labels):
    logits, scores = predict(model, val_bank.reshape(-1, val_bank.shape[-1]))
    n = len(labels)
    # Score each unique image/noise view once, then weight clean 50%, noise 50%.
    mixed_indices = np.r_[np.tile(np.arange(n), len(val_bank)-1), np.arange(n, len(scores))]
    mixed_y = np.tile(labels, 2*(len(val_bank)-1))
    return logits[:n], scores[:n], logits[mixed_indices], scores[mixed_indices], mixed_y


def train_one(model_id, regime, seed, data, banks, normalizer, schedule, args, run_dir):
    start = time.perf_counter()
    model = build_model(model_id, seed)
    initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    train_bank = transform(banks["train"], model_id, normalizer)
    val_bank = transform(banks["val"], model_id, normalizer)
    labels = data["train"]["labels"]
    y = torch.tensor(labels, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y)-y.sum())/y.sum())))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    order_rng = torch.Generator().manual_seed(seed+100000)
    samples = np.arange(len(labels))
    history, best_ap, best_loss, best_epoch, best_state, steps = [], -1., float("inf"), 0, None, 0
    for epoch in range(1, args.epochs+1):
        view = schedule[epoch-1] if regime == "noise_aware" else np.zeros(len(labels), dtype=np.int64)
        x = torch.from_numpy(train_bank[view, samples])
        model.train()
        total_loss = 0.
        for batch in torch.randperm(len(y), generator=order_rng).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(batch)
            steps += 1
        record = {"epoch": epoch, "train_loss": total_loss/len(y),
                  "clean_fraction": float(np.mean(view == 0)), "val_ap": None, "val_loss": None}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            clean_logits, clean_scores, mixed_logits, mixed_scores, mixed_y = validation_scores(model, val_bank, data["val"]["labels"])
            logits, scores, val_y = ((clean_logits, clean_scores, data["val"]["labels"]) if regime == "clean"
                                    else (mixed_logits, mixed_scores, mixed_y))
            ap = average_precision_score(val_y, scores)
            val_loss = float(loss_fn(logits, torch.tensor(val_y, dtype=torch.float32)))
            record.update(val_ap=ap, val_loss=val_loss)
            if ap > best_ap+1e-12 or (abs(ap-best_ap) <= 1e-12 and val_loss < best_loss):
                best_ap, best_loss, best_epoch = ap, val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch % 20 == 0 or epoch == args.epochs:
                print(f"  {model_id}/{regime}/seed{seed}: epoch {epoch}, val AP={ap:.4f}, {time.perf_counter()-start:.1f}s", flush=True)
        history.append(record)
    model.load_state_dict(best_state)
    _, clean_scores, _, mixed_scores, mixed_y = validation_scores(model, val_bank, data["val"]["labels"])
    thresholds = {"clean_val": select_threshold(data["val"]["labels"], clean_scores)[0],
                  "mixed_val": select_threshold(mixed_y, mixed_scores)[0]}
    info = {"model": model_id, "regime": regime, "seed": seed, "best_epoch": best_epoch,
            "epochs": args.epochs, "steps": steps, "train_samples": len(labels),
            "parameters": sum(p.numel() for p in model.parameters()), "thresholds": thresholds,
            "main_threshold_policy": "clean_val" if regime == "clean" else "mixed_val",
            "best_validation_ap": best_ap, "best_validation_loss": best_loss,
            "initial_parameters_sha256": initial_hash, "training_seconds": time.perf_counter()-start}
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"info": info, "state_dict": model.state_dict()}, run_dir/"best_model.pt")
    info["checkpoint_sha256"] = sha256(run_dir/"best_model.pt")
    write_json(run_dir/"training.json", info)
    write_json(run_dir/"history.json", history)
    np.savez_compressed(run_dir/"validation_predictions.npz", clean_scores=clean_scores,
                        clean_labels=data["val"]["labels"], mixed_scores=mixed_scores, mixed_labels=mixed_y)
    return info


def paired_gains(rows):
    output = []
    for model in MODELS:
        for p in sorted({r["p"] for r in rows}):
            entry = {"model": model, "p": p}
            group = [r for r in rows if r["model"] == model and r["p"] == p and r["main"]]
            for metric in ("f1", "pr_auc"):
                differences = []
                for seed in sorted({r["seed"] for r in group}):
                    means = {regime: np.mean([r[metric] for r in group if r["seed"] == seed and r["regime"] == regime]) for regime in REGIMES}
                    differences.append(means["noise_aware"]-means["clean"])
                entry[metric+"_gain_mean"], entry[metric+"_gain_std"] = mean_sd(differences)
                entry[metric+"_positive_seed_pairs"] = int(np.sum(np.array(differences)>1e-8))
            output.append(entry)
    return output


def run(args):
    started = time.perf_counter()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new --output-dir; existing experiments are never overwritten")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, images, audit, normalizer = load_dataset(args.data_path, args.smoke)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "status": "preparing", "smoke": args.smoke, "data_path": str(args.data_path.resolve()),
        "data_sha256": sha256(args.data_path), "training_seeds": args.training_seeds, "noise_seeds": args.noise_seeds,
        "train_probabilities": args.train_probabilities, "test_probabilities": args.test_probabilities,
        "train_noise_views": args.train_noise_views, "epochs": args.epochs, "batch_size": args.batch_size,
        "eval_every": args.eval_every, "learning_rate": args.learning_rate, "optimizer": "Adam, default betas/eps, no weight decay",
        "loss": "BCEWithLogitsLoss, train negative/positive ratio as positive weight",
        "device": "cpu", "cpu_threads": 1, "splits": audit, "normalizer": normalizer,
        "features": {"5D": [EXTENDED_STRUCTURE_TENSOR_FEATURE_NAMES[i] for i in FIVE_COLUMNS], "8D": EXTENDED_STRUCTURE_TENSOR_FEATURE_NAMES},
        "models": {m: {"parameters": sum(p.numel() for p in build_model(m, 0).parameters()),
                       "description": {"5d_qnn": "5 qubits, L3, RY/RZ data reuploading, RZ/RY/RZ trainable rotations, CNOT ring, all Z readout",
                                       "8d_qnn": "8 qubits, L2, same gates, learned Y/Z input scales, all Z + ring-neighbor ZZ readout",
                                       "5d_mlp": "5-32-16-1 ReLU MLP; PyTorch implementation",
                                       "8d_mlp": "8-48-24-1 ReLU MLP; PyTorch implementation"}[m]} for m in MODELS},
        "preprocessing": "Both fit z-score on clean training only. QNN clips z to [-3,3] and scales pi/3; MLP uses unclipped z, matching its standard preprocessing. Not a preprocessing-matched circuit-only comparison.",
        "noise": "Full-image independent pixels: p/2 zero, p/2 one, 1-p unchanged; before 9x9 patch extraction; paired across all models",
        "noise_coupling": "Nested masks across p; independent namespaces for train, val, test",
        "train_mixture": "Per source image and epoch: 50% clean, otherwise uniform training p and cached view; one view per original sample per epoch",
        "validation": "Clean models select clean-val AP; aware models select 50% clean + 50% uniformly weighted noisy-val AP; AP ties lower BCE; identical evaluation epochs for all models",
        "thresholds": "Best validation F1 over unique scores; ties lowest threshold; fixed for all test p; clean_val and mixed_val both retained",
        "main_curves": "clean-trained/clean_val versus noise-aware/mixed_val; gains include validation/checkpoint/threshold adaptation",
        "aggregation": "Average noise repeats within each training seed, then mean and sample SD across training seeds; not confidence intervals",
        "metric_pr_auc": "Tie-grouped non-interpolated average precision, not trapezoidal AUC",
        "no_test_selection": True, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__), ROOT/"scripts/qnn_5d8d_torch.py", ROOT/"scripts/run_qpp_schmidt_saltpepper_noise_aware.py",
            ROOT/"scripts/run_qpp_schmidt_gaussian_noise_aware.py", ROOT/"scripts/run_phase_schmidt_matched_comparison.py",
            ROOT/"qcd_data/features.py", ROOT/"qcd_data/synthetic.py", ROOT/"qnn_circuit.py")},
    }
    write_json(args.output_dir/"protocol.json", protocol)
    banks, metadata = prepare_banks(data, images, args)
    del images
    cache = {f"{s}_{k}": v for s, parts in data.items() for k, v in parts.items()}
    cache.update({f"{s}_bank": v for s, v in banks.items()})
    np.savez_compressed(args.output_dir/"feature_cache.npz", **cache)
    write_json(args.output_dir/"feature_cache_metadata.json", metadata)
    protocol.update(status="training", feature_cache_sha256=sha256(args.output_dir/"feature_cache.npz"))
    write_json(args.output_dir/"protocol.json", protocol)
    training = []
    for seed in args.training_seeds:
        schedule, ids, choices = training_schedule(data["train"]["ids"], seed, args.epochs, len(banks["train"]))
        np.savez_compressed(args.output_dir/f"augmentation_schedule_seed_{seed}.npz", image_ids=ids, view_by_epoch_image=choices)
        for model_id in MODELS:
            for regime in REGIMES:
                print(f"Training {len(training)+1}/{len(args.training_seeds)*8}: {model_id}, {regime}, seed {seed}", flush=True)
                run_dir = args.output_dir/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
                training.append(train_one(model_id, regime, seed, data, banks, normalizer, schedule, args, run_dir))
                write_json(args.output_dir/"training_summary.json", training)
    assert len({info["steps"] for info in training}) == 1
    for seed in args.training_seeds:
        for model_id in MODELS:
            assert len({info["initial_parameters_sha256"] for info in training if info["seed"] == seed and info["model"] == model_id}) == 1
    protocol["status"] = "all_training_finished_before_test"
    write_json(args.output_dir/"protocol.json", protocol)
    print("All checkpoint selection complete; starting held-out test inference.", flush=True)
    rows = []
    for info in training:
        model_id, regime, seed = info["model"], info["regime"], info["seed"]
        run_dir = args.output_dir/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
        model = build_model(model_id, seed)
        assert sha256(run_dir/"best_model.pt") == info["checkpoint_sha256"]
        checkpoint = torch.load(run_dir/"best_model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        scores_all = []
        for features, spec in zip(banks["test"], metadata["test"]):
            _, scores = predict(model, transform(features, model_id, normalizer))
            scores_all.append(scores)
            for policy, threshold in info["thresholds"].items():
                rows.append({"model": model_id, "regime": regime, "seed": seed,
                             "p": spec["p"], "noise_seed": spec["noise_seed"], "threshold_policy": policy,
                             "threshold": threshold, "parameters": info["parameters"],
                             "main": policy == info["main_threshold_policy"], **metrics(data["test"]["labels"], scores, threshold)})
        np.savez_compressed(run_dir/"test_predictions.npz", scores=np.stack(scores_all), labels=data["test"]["labels"],
                            probabilities=np.array([s["p"] for s in metadata["test"]]),
                            noise_seeds=np.array([s["noise_seed"] for s in metadata["test"]]))
        print(f"  Evaluated {model_id}/{regime}/seed{seed}", flush=True)
    summary, gains = summarize(rows), paired_gains(rows)
    write_json(args.output_dir/"results.json", {"raw": rows, "summary": summary, "paired_gains": gains})
    for name, values in (("raw_results", rows), ("summary", summary), ("paired_gains", gains)):
        write_csv(args.output_dir/f"{name}.csv", values)
    protocol.update(status="complete", completed_trainings=len(training), elapsed_seconds=time.perf_counter()-started)
    write_json(args.output_dir/"protocol.json", protocol)
    print(f"Complete: {len(training)} trainings, {len(rows)} metric rows, {protocol['elapsed_seconds']:.1f}s", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=ALIGNED_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/qnn_5d8d_saltpepper_noise_aware")
    parser.add_argument("--training-seeds", type=lambda s: [int(v) for v in s.split(",")], default=[17, 29, 41, 53, 67])
    parser.add_argument("--noise-seeds", type=lambda s: [int(v) for v in s.split(",")], default=[1001, 2003, 3001])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=.01)
    parser.add_argument("--train-noise-views", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    args.train_probabilities = [.01, .02, .04, .06, .08, .10]
    args.test_probabilities = [0., .005, .01, .02, .03, .04, .05, .06, .08, .10, .15, .20]
    if args.smoke:
        args.output_dir = args.output_dir.with_name(args.output_dir.name+"_smoke")
        args.training_seeds, args.noise_seeds = args.training_seeds[:1], args.noise_seeds[:1]
        args.epochs, args.eval_every, args.train_noise_views = 2, 1, 2
        args.train_probabilities, args.test_probabilities = [.02, .08], [0., .04, .15]
    for seeds in (args.training_seeds, args.noise_seeds):
        if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
            parser.error("Seeds must be unique nonnegative integers")
    if min(args.epochs, args.batch_size, args.eval_every, args.train_noise_views) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Epochs, batch size, evaluation interval, views and learning rate must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
