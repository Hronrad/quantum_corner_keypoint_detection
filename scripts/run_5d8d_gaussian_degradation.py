"""Fresh, paired clean training followed by a dense held-out Gaussian sweep.

Six models include two MLP input-mapping controls. No noise-aware training,
test-selected thresholds or model selection. Existing archives are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_5d8d_saltpepper_noise_aware import (
    ROOT, ALIGNED_DATA, FIVE_COLUMNS, load_dataset, transform, predict,
    extract_patches, extract_extended_structure_tensor_features,
)
from qnn_5d8d_torch import build_model
from run_qpp_schmidt_gaussian_noise_aware import noisy_image, mean_sd
from run_phase_schmidt_matched_comparison import (
    metrics, select_threshold, average_precision_score, sha256, write_json,
)

MODELS = ("5d_qnn", "5d_mlp", "8d_qnn", "8d_mlp", "5d_mlp_clipped", "8d_mlp_clipped")
METRICS = ("f1", "pr_auc", "precision", "recall")
PRIMARY_MAX = .20


def make_model(model_id, seed):
    return build_model(model_id.removesuffix("_clipped"), seed)


def inputs(features, model_id, normalizer):
    route = model_id.split("_")[0] + "_qnn" if model_id.endswith("_clipped") else model_id
    return transform(features, route, normalizer)


def gaussian_features(images, ids, centers, sigma, noise_seed):
    patches = np.empty((len(ids), 9, 9), np.float32)
    for image_id in np.unique(ids):
        positions = np.flatnonzero(ids == image_id)
        image = noisy_image(images[image_id], sigma, "test", noise_seed, int(image_id))
        patches[positions] = extract_patches(image, centers[positions], 9)
    return extract_extended_structure_tensor_features(patches)


def train_one(model_id, seed, data, normalizer, args, directory):
    start = time.perf_counter()
    model = make_model(model_id, seed)
    initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    x = torch.from_numpy(inputs(data["train"]["features"], model_id, normalizer))
    val_x = inputs(data["val"]["features"], model_id, normalizer)
    y = torch.tensor(data["train"]["labels"], dtype=torch.float32)
    val_y = data["val"]["labels"]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y)-y.sum())/y.sum())))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    order = torch.Generator().manual_seed(seed+100000)
    history, best_ap, best_loss, best_state, best_epoch, steps = [], -1., float("inf"), None, 0, 0
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.
        for batch in torch.randperm(len(y), generator=order).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            steps += 1
        record = {"epoch": epoch, "train_loss": total_loss/len(y)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            logits, scores = predict(model, val_x)
            ap = average_precision_score(val_y, scores)
            val_loss = float(loss_fn(logits, torch.tensor(val_y, dtype=torch.float32)))
            record.update(val_ap=ap, val_loss=val_loss)
            if ap > best_ap+1e-12 or (abs(ap-best_ap) <= 1e-12 and val_loss < best_loss):
                best_ap, best_loss, best_epoch = ap, val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch % 20 == 0 or epoch == args.epochs:
                print(f"  {model_id}/seed{seed}: epoch {epoch}, clean val AP={ap:.4f}, {time.perf_counter()-start:.1f}s", flush=True)
        history.append(record)
    model.load_state_dict(best_state)
    _, scores = predict(model, val_x)
    threshold, val_f1 = select_threshold(val_y, scores)
    info = {"model": model_id, "seed": seed, "best_epoch": best_epoch, "steps": steps,
            "parameters": sum(p.numel() for p in model.parameters()), "threshold": threshold,
            "validation_f1": val_f1, "validation_ap": best_ap, "validation_loss": best_loss,
            "initial_parameters_sha256": initial_hash, "seconds": time.perf_counter()-start}
    directory.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": model.state_dict(), "info": info}, directory/"best_model.pt")
    info["checkpoint_sha256"] = sha256(directory/"best_model.pt")
    np.savez_compressed(directory/"validation_predictions.npz", scores=scores, labels=val_y)
    write_json(directory/"training.json", info)
    write_json(directory/"history.json", history)
    return info


def aggregate(rows, sigmas, seeds):
    per_seed, summary, integrals, comparisons = [], [], [], []
    for model in MODELS:
        for seed in seeds:
            clean = next(r for r in rows if r["model"] == model and r["seed"] == seed and r["sigma"] == 0)
            for sigma in sigmas:
                group = [r for r in rows if (r["model"], r["seed"], r["sigma"]) == (model, seed, sigma)]
                entry = {"model": model, "seed": seed, "sigma": sigma, "noise_repeats": len(group)}
                for metric in METRICS:
                    entry[metric] = float(np.mean([r[metric] for r in group]))
                for metric in ("f1", "pr_auc"):
                    assert clean[metric] > 0
                    entry[metric+"_retention"] = entry[metric]/clean[metric]
                    entry[metric+"_drop"] = clean[metric]-entry[metric]
                per_seed.append(entry)
        for sigma in sigmas:
            group = [r for r in per_seed if r["model"] == model and r["sigma"] == sigma]
            entry = {"model": model, "sigma": sigma}
            for metric in (*METRICS, "f1_retention", "f1_drop", "pr_auc_retention", "pr_auc_drop"):
                entry[metric+"_mean"], entry[metric+"_std"] = mean_sd([r[metric] for r in group])
            summary.append(entry)
        for seed in seeds:
            group = [r for r in per_seed if r["model"] == model and r["seed"] == seed and r["sigma"] <= PRIMARY_MAX]
            x = np.array([r["sigma"] for r in group])
            entry = {"model": model, "seed": seed, "sigma_max": float(x[-1])}
            for metric in ("f1", "f1_retention", "f1_drop", "pr_auc", "pr_auc_retention"):
                entry[metric+"_area"] = float(np.trapezoid([r[metric] for r in group], x)/x[-1])
            integrals.append(entry)
    for dim in (5, 8):
        for baseline in (f"{dim}d_mlp", f"{dim}d_mlp_clipped"):
            for metric in ("f1_area", "f1_retention_area", "f1_drop_area", "pr_auc_area", "pr_auc_retention_area"):
                differences = []
                for seed in seeds:
                    q = next(r for r in integrals if r["model"] == f"{dim}d_qnn" and r["seed"] == seed)
                    m = next(r for r in integrals if r["model"] == baseline and r["seed"] == seed)
                    differences.append(q[metric]-m[metric])
                mean, sd = mean_sd(differences)
                comparisons.append({"dimension": dim, "baseline": baseline, "metric": metric,
                                    "qnn_minus_mlp_mean": mean, "qnn_minus_mlp_sd": sd,
                                    "paired_differences": differences, "positive_seed_pairs": int(np.sum(np.array(differences)>0)),
                                    "negative_seed_pairs": int(np.sum(np.array(differences)<0))})
    return {"raw": rows, "per_seed": per_seed, "summary": summary,
            "integrals_per_seed": integrals, "paired_area_comparisons": comparisons}


def run(args):
    started = time.perf_counter()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new output directory; experiments are never overwritten.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, images, split_audit, normalizer = load_dataset(args.data_path, args.smoke)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), ROOT/"scripts/qnn_5d8d_torch.py",
                    ROOT/"scripts/run_5d8d_saltpepper_noise_aware.py",
                    ROOT/"scripts/run_qpp_schmidt_gaussian_noise_aware.py",
                    ROOT/"scripts/run_qpp_schmidt_saltpepper_noise_aware.py",
                    ROOT/"scripts/run_phase_schmidt_matched_comparison.py",
                    ROOT/"qcd_data/features.py", ROOT/"qcd_data/synthetic.py"]
    protocol = {
        "status": "training", "smoke": args.smoke, "data_path": str(args.data_path.resolve()),
        "data_sha256": sha256(args.data_path), "splits": split_audit, "normalizer": normalizer,
        "training_seeds": args.training_seeds, "noise_seeds": args.noise_seeds, "sigmas": args.sigmas,
        "primary_integral_range": [0., PRIMARY_MAX], "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "eval_every": args.eval_every,
        "models": {m: {"parameters": sum(p.numel() for p in make_model(m, 0).parameters())} for m in MODELS},
        "training": "Clean only; same full training data, minibatch order and update count; Adam without weight decay; positive-weighted BCE (negative/positive training ratio).",
        "selection": "Clean validation AP every 5 epochs (or configured interval); AP ties lower clean validation BCE. All selection complete before test noise generation/inference.",
        "threshold": "Maximize clean-validation F1, ties lowest threshold; frozen across test sigmas and noise repeats.",
        "preprocessing": "Clean-training z-score only. QNN clips z to [-3,3] then multiplies pi/3. Standard MLP: unclipped z. Control MLP: exactly QNN input mapping; same architecture/init as standard MLP.",
        "noise": "Full-image Gaussian: clip(image + sigma*Z, 0, 1), Z~N(0,1); then extract 9x9 patches and features. Shared field per image/noise seed across sigmas and all models.",
        "aggregation": "Average noise repeats within each training seed; retain F1(sigma)/F1(0) per seed; mean and sample SD across training seeds, not CI.",
        "primary_question": "Does QNN degrade more slowly? Compare normalized trapezoid integral of F1 retention on [0,0.20], alongside absolute F1, F1 drop and AP; retain all seeds and strengths.",
        "secondary_range": "sigma=0.25,0.30 are additional stress tests, not included in primary integral.",
        "limitations": "Single existing synthetic image-level split; parameters not matched; no per-model hyperparameter search; ideal statevector simulation; repeats are not new independent test images.",
        "no_test_selection": True, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
    }
    write_json(args.output_dir/"protocol.json", protocol)
    training = []
    for seed in args.training_seeds:
        for model in MODELS:
            print(f"Training {len(training)+1}/{len(args.training_seeds)*len(MODELS)}: {model}, seed {seed}", flush=True)
            directory = args.output_dir/"runs"/f"seed_{seed}"/model
            training.append(train_one(model, seed, data, normalizer, args, directory))
            write_json(args.output_dir/"training_summary.json", training)
    assert len({r["steps"] for r in training}) == 1
    for seed in args.training_seeds:
        for dim in (5, 8):
            assert len({r["initial_parameters_sha256"] for r in training if r["seed"] == seed and r["model"] in (f"{dim}d_mlp", f"{dim}d_mlp_clipped")}) == 1
    protocol["status"] = "all_training_finished_before_test"
    write_json(args.output_dir/"protocol.json", protocol)
    specs = [(0., 0)] + [(s, n) for s in args.sigmas if s > 0 for n in args.noise_seeds]
    bank = [data["test"]["features"]]
    for i, (sigma, noise_seed) in enumerate(specs[1:], 1):
        bank.append(gaussian_features(images, data["test"]["ids"], data["test"]["centers"], sigma, noise_seed))
        if i % 10 == 0 or i == len(specs)-1:
            print(f"Gaussian feature cache {i}/{len(specs)-1}", flush=True)
    bank = np.stack(bank)
    del images
    np.savez_compressed(args.output_dir/"test_feature_cache.npz", features=bank,
                        labels=data["test"]["labels"], image_ids=data["test"]["ids"], centers=data["test"]["centers"],
                        sigmas=np.array([s for s,n in specs]), noise_seeds=np.array([n for s,n in specs]))
    protocol["feature_cache_sha256"] = sha256(args.output_dir/"test_feature_cache.npz")
    write_json(args.output_dir/"protocol.json", protocol)
    rows = []
    for info in training:
        model_id, seed = info["model"], info["seed"]
        directory = args.output_dir/"runs"/f"seed_{seed}"/model_id
        assert sha256(directory/"best_model.pt") == info["checkpoint_sha256"]
        model = make_model(model_id, seed)
        model.load_state_dict(torch.load(directory/"best_model.pt", map_location="cpu", weights_only=False)["state_dict"])
        scores_all = []
        for features, (sigma, noise_seed) in zip(bank, specs):
            _, scores = predict(model, inputs(features, model_id, normalizer))
            scores_all.append(scores)
            rows.append({"model": model_id, "seed": seed, "sigma": sigma, "noise_seed": noise_seed,
                         "threshold": info["threshold"], **metrics(data["test"]["labels"], scores, info["threshold"])})
        np.savez_compressed(directory/"test_predictions.npz", scores=np.stack(scores_all), labels=data["test"]["labels"],
                            sigmas=np.array([s for s,n in specs]), noise_seeds=np.array([n for s,n in specs]))
        print(f"Evaluated {model_id}/seed{seed}: {len(specs)} views", flush=True)
    write_json(args.output_dir/"results.json", aggregate(rows, args.sigmas, args.training_seeds))
    protocol.update(status="complete", completed_trainings=len(training), metric_rows=len(rows),
                    elapsed_seconds=time.perf_counter()-started)
    write_json(args.output_dir/"protocol.json", protocol)
    print(f"Complete: {len(training)} trainings, {len(rows)} rows, {protocol['elapsed_seconds']:.1f}s", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=ALIGNED_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/qnn_5d8d_gaussian_degradation")
    parser.add_argument("--training-seeds", type=lambda s: [int(v) for v in s.split(",")], default=[17,29,41,53,67])
    parser.add_argument("--noise-seeds", type=lambda s: [int(v) for v in s.split(",")], default=[1001,2003,3001,4001,5003])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=.01)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    args.sigmas = [round(i*.01, 2) for i in range(21)] + [.25, .30]
    if args.smoke:
        args.output_dir = args.output_dir.with_name(args.output_dir.name+"_smoke")
        args.training_seeds, args.noise_seeds = args.training_seeds[:1], args.noise_seeds[:1]
        args.epochs, args.eval_every, args.sigmas = 2, 1, [0., .04, .20]
    for seeds in (args.training_seeds, args.noise_seeds):
        if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
            parser.error("Seeds must be distinct nonnegative integers")
    if min(args.epochs, args.batch_size, args.eval_every) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Training arguments must be positive and finite")
    return args


if __name__ == "__main__":
    run(parse_args())
