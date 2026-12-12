"""Clean versus Gaussian-noise-aware training of phase QPP and Schmidt-QPP.

Two original-route models (phase 16p, Schmidt 25p) and a phase 25p readout
control share splits, update counts, initial quantum angles, and paired noise.
All checkpoints are selected before any test inference.  Test noise is added
to whole images, not directly to eigenvalues.  Nothing is submitted to hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "qpp_corner_qnn_github_package" / "src", ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from qcd_data.features import extract_extended_structure_tensor_features
from qcd_data.synthetic import extract_patches
from qpp_corner.qnn_torch import DataReuploadingQNN2, SchmidtQPPQNN2
from qpp_corner.matched_encoding import readout_operators
from run_phase_schmidt_matched_comparison import (
    average_precision_score, metrics, select_threshold, sha256, write_csv, write_json,
)

MODELS = ("phase_16p", "schmidt_25p", "phase_25p")
REGIMES = ("clean", "noise_aware")
SPLIT_CODES = {"train": 1100, "val": 2200, "test": 3300}
# Same operator order as the current SchmidtQPPQNN2 implementation.
SCHMIDT_ORDER = [3, 4, 0, 5, 6, 1, 7, 8, 2, 9, 10, 11]


class PhaseReadout25(DataReuploadingQNN2):
    """Original phase angle/re-uploading circuit with the Schmidt 12-observable head."""
    def __init__(self):
        super().__init__(n_layers=2)
        self.head = nn.Linear(12, 1)
        self.register_buffer("operators", readout_operators(12)[SCHMIDT_ORDER])

    def observables(self, phi):
        state = self.statevector(phi)
        return torch.einsum("bi,kij,bj->bk", state.conj(), self.operators, state).real


def build_model(model_id, seed):
    # Override all random parameters using an explicit, paired generator.
    torch.manual_seed(seed)
    if model_id == "phase_16p":
        model = DataReuploadingQNN2(n_layers=2)
    elif model_id == "phase_25p":
        model = PhaseReadout25()
    elif model_id == "schmidt_25p":
        model = SchmidtQPPQNN2(n_layers=2)
    else:
        raise ValueError(model_id)
    generator = torch.Generator().manual_seed(seed)
    angles = 0.05 * torch.randn(2, 2, 3, generator=generator)
    weights = 0.05 * torch.randn(12, generator=generator)
    if model_id == "phase_16p":
        weights = weights[[2, 5, 8]]  # ZI, IZ, ZZ in Schmidt order
    with torch.no_grad():
        model.theta.copy_(angles)
        model.head.weight.copy_(weights[None])
        model.head.bias.zero_()
    expected = 16 if model_id == "phase_16p" else 25
    assert sum(p.numel() for p in model.parameters()) == expected
    return model


def phase_transform(spectrum, normalizer):
    z = (np.asarray(spectrum, np.float32) - np.asarray(normalizer["mean"], np.float32)) / np.asarray(normalizer["std"], np.float32)
    return (np.clip(z, -3., 3.) * (math.pi / 3.)).astype(np.float32)


def transform(spectrum, model_id, normalizer):
    return phase_transform(spectrum, normalizer) if model_id.startswith("phase") else np.asarray(spectrum, np.float32)


def noisy_image(image, sigma, split, noise_seed, image_id):
    """A split/view/image-specific N(0,1) field is reused across sigma values."""
    if sigma < 0:
        raise ValueError("Noise sigma must be non-negative")
    image = np.asarray(image, np.float32)
    if sigma == 0:
        return image.copy()
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_CODES[split], noise_seed, image_id]))
    field = rng.standard_normal(image.shape).astype(np.float32)
    return np.clip(image + np.float32(sigma) * field, 0., 1.).astype(np.float32)


def extract_spectrum(images, ids, centers, sigma, split, noise_seed):
    patches = np.empty((len(ids), 9, 9), np.float32)
    for image_id in np.unique(ids):
        positions = np.flatnonzero(ids == image_id)
        image = noisy_image(images[image_id], sigma, split, noise_seed, int(image_id))
        patches[positions] = extract_patches(image, centers[positions], 9)
    features = extract_extended_structure_tensor_features(patches)
    return np.maximum(features[:, [5, 6]], 0.).astype(np.float32)


def load_dataset(path, smoke):
    data, audit, seen = {}, {}, []
    with np.load(path, allow_pickle=False) as payload:
        images = payload["images"].copy()
        names = payload["feature_names"].tolist()
        columns = [names.index("lambda1"), names.index("lambda2")]
        for split in ("train", "val", "test"):
            all_ids = payload[f"{split}_image_ids"]
            unique = set(all_ids.tolist())
            if any(unique & other for other in seen):
                raise ValueError("Source-image leakage between splits")
            if unique != set(payload[f"split_{split}_image_ids"].tolist()):
                raise ValueError("Split metadata mismatch")
            seen.append(unique)
            selected = np.arange(len(all_ids))
            if smoke:
                # Keep complete images and the original positive prevalence.
                selected = np.flatnonzero(np.isin(all_ids, sorted(unique)[:8]))
            ids = all_ids[selected].astype(np.int64)
            centers = payload[f"{split}_centers"][selected].astype(np.float32)
            labels = payload[f"y_{split}"][selected].astype(np.int64)
            spectrum = np.maximum(payload[f"X_{split}"][selected][:, columns], 0.).astype(np.float32)
            reproduced = extract_spectrum(images, ids, centers, 0., split, 0)
            np.testing.assert_allclose(reproduced, spectrum, rtol=1e-6, atol=1e-6)
            if set(labels.tolist()) != {0, 1}:
                raise ValueError("Every split must contain both classes")
            data[split] = {"ids": ids, "centers": centers, "labels": labels, "spectrum": spectrum}
            audit[split] = {
                "samples": len(labels), "source_images": len(np.unique(ids)),
                "positive_fraction": float(labels.mean()), "positive_samples": int(labels.sum()),
                "clean_feature_max_reproduction_error": float(np.max(np.abs(reproduced - spectrum))),
                "image_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            }
    mean, std = data["train"]["spectrum"].mean(0), data["train"]["spectrum"].std(0)
    normalizer = {"mean": mean.tolist(), "std": np.where(std < 1e-8, 1., std).tolist(), "clip": 3.}
    return data, images, audit, normalizer


def prepare_banks(data, images, args):
    banks, metadata = {}, {}
    for split in ("train", "val", "test"):
        specs = [(0., 0)]
        if split == "train":
            specs += [(s, 41001 + v) for s in args.train_sigmas for v in range(args.train_noise_views)]
        elif split == "val":
            specs += [(s, 52001) for s in args.train_sigmas]
        else:
            specs += [(s, seed) for s in args.test_sigmas if s > 0 for seed in args.noise_seeds]
        values = [data[split]["spectrum"]]
        for index, (sigma, seed) in enumerate(specs[1:], 1):
            values.append(extract_spectrum(images, data[split]["ids"], data[split]["centers"], sigma, split, seed))
            if index % 6 == 0 or index == len(specs) - 1:
                print(f"Feature cache {split}: {index}/{len(specs)-1} noisy views", flush=True)
        banks[split] = np.stack(values)
        metadata[split] = [{"sigma": float(s), "noise_seed": int(seed)} for s, seed in specs]
    return banks, metadata


def mixed_validation(bank, labels):
    """50% clean, 50% equally weighted noisy sigmas, using validation images only."""
    n_noisy = len(bank) - 1
    return np.concatenate([bank[0]] * n_noisy + list(bank[1:])), np.tile(labels, 2 * n_noisy)


def training_schedule(ids, seed, epochs, n_views):
    unique, inverse = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(seed + 200000)
    choices = rng.integers(1, n_views, size=(epochs, len(unique)), dtype=np.int16)
    choices[rng.random(choices.shape) < .5] = 0
    return choices[:, inverse], unique, choices


def predict(model, values, batch_size=4096):
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            logits.append(model(torch.as_tensor(values[start:start+batch_size], dtype=torch.float32)))
    logits = torch.cat(logits)
    return logits, torch.sigmoid(logits.double()).numpy()


def train_one(model_id, regime, seed, data, banks, normalizer, schedule, args, run_dir):
    started = time.perf_counter()
    model = build_model(model_id, seed)
    train_bank = transform(banks["train"], model_id, normalizer)
    labels = data["train"]["labels"]
    y = torch.tensor(labels, dtype=torch.float32)
    val_clean = transform(banks["val"][0], model_id, normalizer)
    val_mixed_raw, val_mixed_y = mixed_validation(banks["val"], data["val"]["labels"])
    val_mixed = transform(val_mixed_raw, model_id, normalizer)
    val_x, val_y = (val_clean, data["val"]["labels"]) if regime == "clean" else (val_mixed, val_mixed_y)
    val_y_tensor = torch.tensor(val_y, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y) - y.sum()) / y.sum())))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    order_rng = torch.Generator().manual_seed(seed + 100000)
    history, best_state, best_ap, best_loss, best_epoch = [], None, -1., float("inf"), 0
    samples = np.arange(len(labels))
    steps = 0
    init_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    for epoch in range(1, args.epochs + 1):
        view = schedule[epoch-1] if regime == "noise_aware" else np.zeros(len(samples), dtype=np.int64)
        x = torch.from_numpy(train_bank[view, samples])
        order = torch.randperm(len(y), generator=order_rng)
        model.train()
        total_loss = 0.
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            steps += 1
        logits, scores = predict(model, val_x)
        ap = average_precision_score(val_y, scores)
        val_loss = float(loss_fn(logits, val_y_tensor))
        history.append({"epoch": epoch, "train_loss": total_loss/len(y), "val_ap": ap,
                        "val_loss": val_loss, "clean_training_fraction": float(np.mean(view == 0))})
        if ap > best_ap + 1e-12 or (abs(ap-best_ap) <= 1e-12 and val_loss < best_loss):
            best_ap, best_loss, best_epoch = ap, val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0:
            print(f"  {model_id}/{regime}/seed{seed} epoch {epoch}/{args.epochs}, val AP={ap:.4f}", flush=True)
    model.load_state_dict(best_state)
    _, clean_scores = predict(model, val_clean)
    _, mixed_scores = predict(model, val_mixed)
    thresholds = {"clean_val": select_threshold(data["val"]["labels"], clean_scores)[0],
                  "mixed_val": select_threshold(val_mixed_y, mixed_scores)[0]}
    run_dir.mkdir(parents=True, exist_ok=False)
    info = {"model": model_id, "regime": regime, "seed": seed, "best_epoch": best_epoch,
            "epochs": args.epochs, "steps": steps, "thresholds": thresholds,
            "main_threshold_policy": "clean_val" if regime == "clean" else "mixed_val",
            "checkpoint_validation": "clean" if regime == "clean" else "50_percent_clean_mixture",
            "best_validation_ap": best_ap, "best_validation_loss": best_loss,
            "parameters": sum(p.numel() for p in model.parameters()), "initial_parameters_sha256": init_hash,
            "training_seconds": time.perf_counter()-started}
    torch.save({"info": info, "state_dict": model.state_dict()}, run_dir / "best_model.pt")
    write_json(run_dir / "training.json", info)
    write_csv(run_dir / "history.csv", history)
    np.savez_compressed(run_dir / "validation_predictions.npz", clean_scores=clean_scores,
                        clean_labels=data["val"]["labels"], mixed_scores=mixed_scores, mixed_labels=val_mixed_y)
    return info


def mean_sd(values):
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array)>1 else 0.


def summarize(rows):
    output = []
    keys = sorted({(r["model"], r["regime"], r["threshold_policy"], r["sigma"]) for r in rows})
    for model, regime, policy, sigma in keys:
        group = [r for r in rows if (r["model"],r["regime"],r["threshold_policy"],r["sigma"]) == (model,regime,policy,sigma)]
        seeds = sorted({r["seed"] for r in group})
        entry = {"model":model,"regime":regime,"threshold_policy":policy,"sigma":sigma,
                 "training_seeds":len(seeds),"noise_repeats":len(group)//len(seeds),
                 "main": policy == ("clean_val" if regime=="clean" else "mixed_val")}
        for metric in ("f1","pr_auc","precision","recall","accuracy"):
            per_seed = [np.mean([r[metric] for r in group if r["seed"]==seed]) for seed in seeds]
            entry[metric+"_mean"],entry[metric+"_std"] = mean_sd(per_seed)
            _,entry[metric+"_raw_std"] = mean_sd([r[metric] for r in group])
            entry[metric+"_within_noise_std"] = float(np.mean([
                mean_sd([r[metric] for r in group if r["seed"]==seed])[1] for seed in seeds]))
        output.append(entry)
    return output


def paired_gains(rows):
    main = [r for r in rows if r["main"]]
    output = []
    for model in MODELS:
        for sigma in sorted({r["sigma"] for r in main}):
            group = [r for r in main if r["model"]==model and r["sigma"]==sigma]
            entry = {"model":model,"sigma":sigma}
            for metric in ("f1","pr_auc"):
                gains = []
                for seed in sorted({r["seed"] for r in group}):
                    means = {regime:np.mean([r[metric] for r in group if r["seed"]==seed and r["regime"]==regime]) for regime in REGIMES}
                    gains.append(means["noise_aware"]-means["clean"])
                entry[metric+"_gain_mean"],entry[metric+"_gain_std"] = mean_sd(gains)
                entry[metric+"_positive_seed_pairs"] = int(np.sum(np.array(gains)>1e-8))
            output.append(entry)
    return output


def run(args):
    started = time.perf_counter()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Refusing a nonempty output directory. Choose a new --output-dir.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, images, audit, normalizer = load_dataset(args.data_path, args.smoke)
    protocol = {
        "status":"preparing", "smoke":args.smoke, "data_path":str(args.data_path.resolve()),
        "data_sha256":sha256(args.data_path), "training_seeds":args.training_seeds,
        "noise_seeds":args.noise_seeds,"train_sigmas":args.train_sigmas,"test_sigmas":args.test_sigmas,
        "train_noise_views":args.train_noise_views,"epochs":args.epochs,"batch_size":args.batch_size,
        "learning_rate":args.learning_rate,"optimizer":"Adam, default betas/eps, no weight decay",
        "loss":"BCEWithLogits, positive weight computed on clean training labels",
        "cpu_threads":1,"device":"cpu exact statevector","splits":audit,"normalizer":normalizer,
        "models":{"phase_16p":"2q L2 Ry/Rz standardized lambda re-uploading, ZI/IZ/ZZ head",
                  "schmidt_25p":"2q L2 single normalized-spectrum Schmidt preparation, 12-observable head",
                  "phase_25p":"phase circuit with the exact Schmidt 12-observable head; readout/parameter control only"},
        "noise":"I_noisy=clip(I+sigma*z,0,1), full-image independent Gaussian pixels before 9x9 patch extraction",
        "noise_coupling":"same standard-normal field across sigmas per split/noise_seed/image_id; independent split namespaces",
        "train_mixture":"per image per epoch: P(clean)=0.5; otherwise uniform sigma and cached independent view; one view per original patch per epoch",
        "validation":"clean training selects clean-val AP; noise-aware selects AP on 50% clean + 50% uniformly weighted noisy validation; AP ties use lower BCE",
        "thresholds":"one exact best-val-F1 threshold per checkpoint/policy; frozen across sigma; ties choose lowest threshold; clean_val and mixed_val both retained",
        "main_curves":"clean-trained/clean-val threshold versus noise-aware-trained/mixed-val threshold; includes validation adaptation",
        "no_test_selection":True,"metric_pr_auc":"non-interpolated average precision, tie-grouped; not trapezoidal AUC",
        "aggregation":"average paired noise repeats within training seed, then mean and sample SD across training seeds",
        "python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
        "source_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (
            Path(__file__), ROOT/"scripts/run_phase_schmidt_matched_comparison.py",
            ROOT/"qcd_data/features.py",ROOT/"qcd_data/synthetic.py",
            ROOT/"qpp_corner_qnn_github_package/src/qpp_corner/qnn_torch.py",
            ROOT/"qpp_corner_qnn_github_package/src/qpp_corner/matched_encoding.py")},
    }
    write_json(args.output_dir/"protocol.json",protocol)
    banks, bank_metadata = prepare_banks(data, images, args)
    del images
    cache_arrays = {f"{s}_{k}":v for s,parts in data.items() for k,v in parts.items()}
    cache_arrays.update({f"{s}_bank":v for s,v in banks.items()})
    np.savez_compressed(args.output_dir/"feature_cache.npz", **cache_arrays)
    write_json(args.output_dir/"feature_cache_metadata.json",bank_metadata)
    protocol["feature_cache_sha256"] = sha256(args.output_dir/"feature_cache.npz")
    protocol["status"] = "training"
    write_json(args.output_dir/"protocol.json",protocol)
    training = []
    for seed in args.training_seeds:
        schedule, image_ids, image_choices = training_schedule(data["train"]["ids"],seed,args.epochs,len(banks["train"]))
        np.savez_compressed(args.output_dir/f"augmentation_schedule_seed_{seed}.npz",image_ids=image_ids,view_by_epoch_image=image_choices)
        for model_id in MODELS:
            for regime in REGIMES:
                print(f"Training {len(training)+1}/{len(args.training_seeds)*6}: {model_id}, {regime}, seed {seed}",flush=True)
                run_dir = args.output_dir/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
                training.append(train_one(model_id,regime,seed,data,banks,normalizer,schedule,args,run_dir))
    write_json(args.output_dir/"training_summary.json",training)
    protocol["status"] = "all_training_finished_before_test"
    write_json(args.output_dir/"protocol.json",protocol)
    print("All model selection complete. Starting held-out test sweep.",flush=True)
    rows, checkpoints = [], []
    for info in training:
        model_id, regime, seed = info["model"],info["regime"],info["seed"]
        run_dir = args.output_dir/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
        checkpoint = torch.load(run_dir/"best_model.pt",map_location="cpu",weights_only=False)
        model = build_model(model_id,seed)
        model.load_state_dict(checkpoint["state_dict"])
        scores_all = []
        for spectrum,spec in zip(banks["test"],bank_metadata["test"]):
            _,scores = predict(model,transform(spectrum,model_id,normalizer))
            scores_all.append(scores)
            for policy,threshold in info["thresholds"].items():
                rows.append({"model":model_id,"regime":regime,"seed":seed,
                             "sigma":spec["sigma"],"noise_seed":spec["noise_seed"],
                             "threshold_policy":policy,"threshold":threshold,"parameters":info["parameters"],
                             "main":policy==info["main_threshold_policy"],
                             **metrics(data["test"]["labels"],scores,threshold)})
        np.savez_compressed(run_dir/"test_predictions.npz",scores=np.stack(scores_all),labels=data["test"]["labels"],
                            sigmas=np.array([s["sigma"] for s in bank_metadata["test"]]),
                            noise_seeds=np.array([s["noise_seed"] for s in bank_metadata["test"]]))
        checkpoints.append({"path":str((run_dir/"best_model.pt").relative_to(args.output_dir)),"sha256":sha256(run_dir/"best_model.pt")})
    summary, gains = summarize(rows),paired_gains(rows)
    write_json(args.output_dir/"results.json",{"raw":rows,"summary":summary,"paired_gains":gains})
    write_csv(args.output_dir/"raw_results.csv",rows)
    write_csv(args.output_dir/"summary.csv",summary)
    write_csv(args.output_dir/"paired_gains.csv",gains)
    write_json(args.output_dir/"checkpoint_manifest.json",checkpoints)
    protocol.update(status="complete",elapsed_seconds=time.perf_counter()-started,completed_trainings=len(training))
    write_json(args.output_dir/"protocol.json",protocol)
    print(f"Complete: {len(training)} trainings, {len(rows)} metric rows, {protocol['elapsed_seconds']:.1f}s",flush=True)


def integers(value):
    return [int(v) for v in value.split(",")]


def floats(value):
    return sorted(set(float(v) for v in value.split(",")))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path",type=Path,default=ROOT/"data/feature_dataset_extended.npz")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/qpp_schmidt_gaussian_noise_aware")
    parser.add_argument("--training-seeds",type=integers,default=[17,29,41,53,67])
    parser.add_argument("--noise-seeds",type=integers,default=[1001,2003,3001])
    parser.add_argument("--train-sigmas",type=floats,default=[.01,.02,.04,.06,.08,.10])
    parser.add_argument("--test-sigmas",type=floats,default=[0.,.005,.01,.02,.04,.06,.08,.10,.15,.20])
    parser.add_argument("--train-noise-views",type=int,default=4)
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--learning-rate",type=float,default=.01)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.output_dir = args.output_dir.with_name(args.output_dir.name+"_smoke")
        args.training_seeds=args.training_seeds[:1]
        args.noise_seeds=args.noise_seeds[:1]
        args.train_sigmas=[.02,.08]
        args.test_sigmas=[0.,.04,.15]
        args.train_noise_views=2
        args.epochs=min(args.epochs,2)
    args.test_sigmas=sorted(set([0.,*args.test_sigmas]))
    if not args.train_sigmas or min(args.train_sigmas)<=0 or min(args.test_sigmas)<0:
        parser.error("Training sigmas must be positive; test sigmas must be nonnegative")
    if args.epochs<1 or args.batch_size<1 or args.train_noise_views<1:
        parser.error("Epochs, batch size and views must be positive")
    if not args.training_seeds or not args.noise_seeds or min(args.training_seeds+args.noise_seeds)<0:
        parser.error("Provide nonnegative training and noise seeds")
    if len(args.training_seeds)!=len(set(args.training_seeds)) or len(args.noise_seeds)!=len(set(args.noise_seeds)):
        parser.error("Repeated seeds are not independent replicates")
    return args


if __name__ == "__main__":
    run(parse_args())
