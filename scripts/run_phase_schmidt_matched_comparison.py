"""Fair 2 x 2 phase/Schmidt comparison plus upload-schedule controls.

All eight configurations share mu inputs, split, two variational layers,
paired initialization, minibatches, optimizer and a fixed number of updates.
Only the specified encoder, readout budget and upload schedule differ.
Never uses test scores for checkpoint/threshold selection or hyperparameter tuning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qpp_corner_qnn_github_package" / "src"))
from qpp_corner.matched_encoding import MatchedSpectrumQNN


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize_spectrum(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite spectrum")
    values = np.sort(np.maximum(values, 0), axis=1)[:, ::-1].copy()
    total = values.sum(axis=1, keepdims=True)
    mu = values / np.maximum(total, 1e-8)
    mu[total[:, 0] <= 1e-8] = [1., 0.]
    assert np.allclose(mu.sum(axis=1), 1.)
    return mu.astype(np.float32)


def load_data(path, smoke=False):
    result, audit = {}, {}
    with np.load(path, allow_pickle=False) as payload:
        names = payload["feature_names"].tolist()
        columns = [names.index("lambda1"), names.index("lambda2")]
        seen = []
        for split in ("train", "val", "test"):
            image_ids = payload[f"{split}_image_ids"]
            ids = set(image_ids.tolist())
            if any(ids & other for other in seen):
                raise ValueError("Source-image leakage between splits")
            if ids != set(payload[f"split_{split}_image_ids"].tolist()):
                raise ValueError("Stored split metadata and patch IDs disagree")
            seen.append(ids)
            labels = payload[f"y_{split}"].astype(np.int64)
            if set(labels.tolist()) != {0, 1}:
                raise ValueError("Each split must have both classes")
            indices = np.arange(len(labels))
            if smoke:
                rng = np.random.default_rng(991)
                indices = np.sort(np.concatenate([
                    rng.choice(np.flatnonzero(labels == label), min(80, np.sum(labels == label)), replace=False)
                    for label in (0, 1)
                ]))
            raw = payload[f"X_{split}"][indices][:, columns]
            mu = normalize_spectrum(raw)
            result[split] = (mu, labels[indices], image_ids[indices])
            audit[split] = {
                "samples": len(indices), "source_images": len(set(image_ids[indices].tolist())),
                "positive_fraction": float(labels[indices].mean()),
                "zero_energy_samples": int((raw.sum(axis=1) <= 1e-8).sum()),
                "unique_mu_rows": int(len(np.unique(mu, axis=0))),
                "mu_sha256": hashlib.sha256(mu.tobytes()).hexdigest(),
                "labels_sha256": hashlib.sha256(labels[indices].tobytes()).hexdigest(),
            }
    return result, audit


def ranked_counts(labels, scores):
    """Group equal scores before computing PR metrics (no tie-order bias)."""
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    ranked = np.asarray(scores)[order]
    ends = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]
    true_positives = np.cumsum(np.asarray(labels)[order] == 1)[ends]
    return ranked[ends], true_positives, ends + 1


def average_precision_score(labels, scores):
    """Non-interpolated AP = sum(delta recall * precision), as in prior noise runs."""
    _, tp, predicted_positive = ranked_counts(labels, scores)
    recall = tp / max(int(np.sum(labels)), 1)
    return float(np.sum(np.diff(np.r_[0., recall]) * tp / predicted_positive))


def select_threshold(labels, scores):
    thresholds, tp, predicted_positive = ranked_counts(labels, scores)
    f1 = 2 * tp / (predicted_positive + np.sum(labels))
    index = int(np.flatnonzero(f1 == f1.max())[-1])  # lowest threshold wins a tie
    return float(thresholds[index]), float(f1[index])


def metrics(labels, scores, threshold):
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    return {
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "pr_auc": float(average_precision_score(labels, scores)),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "accuracy": (tp + tn) / len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def config_id(encoding, budget, upload):
    return f"{encoding}_{budget}p_{upload}"


def evaluate(model, inputs):
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        # float64 sigmoid avoids unnecessary float32 probability ties.
        scores = torch.sigmoid(logits.double()).cpu().numpy()
    return logits, scores


def train_one(model, data, args, seed, run_dir):
    started = time.perf_counter()
    train_x, train_y, _ = data["train"]
    val_x, val_y, _ = data["val"]
    x = torch.from_numpy(train_x)
    y = torch.tensor(train_y, dtype=torch.float32)
    vx = torch.from_numpy(val_x)
    vy = torch.tensor(val_y, dtype=torch.float32)
    weight = (len(train_y) - train_y.sum()) / train_y.sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(weight)))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(seed + 100000)
    history = []
    best_ap, best_loss, best_epoch = -1., float("inf"), 0
    best_state = None
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        total_loss = 0.
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
            total_loss += float(loss.detach()) * len(batch)
        val_logits, val_scores = evaluate(model, vx)
        val_ap = float(average_precision_score(val_y, val_scores))
        val_loss = float(loss_fn(val_logits, vy))
        history.append({"epoch": epoch, "training_loss": total_loss / len(x),
                        "validation_pr_auc": val_ap, "validation_loss": val_loss})
        if val_ap > best_ap + 1e-12 or (abs(val_ap - best_ap) <= 1e-12 and val_loss < best_loss):
            best_ap, best_loss, best_epoch = val_ap, val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    _, val_scores = evaluate(model, vx)
    threshold, val_f1 = select_threshold(val_y, val_scores)
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {"encoding": model.encoding, "parameters": model.parameter_budget,
              "upload": model.upload, "seed": seed}
    torch.save({"config": config, "state_dict": model.state_dict(), "threshold": threshold,
                "best_epoch": best_epoch}, run_dir / "best_model.pt")
    write_csv(run_dir / "history.csv", history)
    np.savez_compressed(run_dir / "validation_predictions.npz", labels=val_y, scores=val_scores)
    return {"best_epoch": best_epoch, "epochs_run": args.epochs, "optimizer_steps": updates,
            "threshold": threshold, "validation_f1": val_f1, "validation_pr_auc": best_ap,
            "validation_loss": best_loss, "training_seconds": time.perf_counter() - started}


def summarize(rows):
    result = []
    for encoding, budget, upload in itertools.product(("phase", "schmidt"), (16, 25), ("once", "each_layer")):
        group = [r for r in rows if (r["encoding"], r["parameters"], r["upload"]) == (encoding, budget, upload)]
        item = {"model": config_id(encoding, budget, upload), "encoding": encoding,
                "parameters": budget, "upload": upload, "n_seeds": len(group)}
        for metric in ("f1", "pr_auc", "precision", "recall", "accuracy", "best_epoch", "training_seconds"):
            values = np.array([r[metric] for r in group])
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.
        result.append(item)
    return result


def paired_statistics(rows):
    """Descriptive paired-seed bootstrap, conditional on one fixed dataset split."""
    comparisons = []
    for budget in (16, 25):
        comparisons.append(("native_routes", config_id("schmidt", budget, "once"), config_id("phase", budget, "each_layer")))
        for upload in ("once", "each_layer"):
            comparisons.append((f"matched_{upload}", config_id("schmidt", budget, upload), config_id("phase", budget, upload)))
    for encoding, upload in itertools.product(("phase", "schmidt"), ("once", "each_layer")):
        comparisons.append(("budget_25_minus_16", config_id(encoding, 25, upload), config_id(encoding, 16, upload)))
    lookup = {(r["model"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(20261023)
    bootstrap = rng.integers(0, len(seeds), (10000, len(seeds)))
    output = []
    for group, a, b in comparisons:
        for metric in ("f1", "pr_auc"):
            difference = np.array([lookup[(a, seed)][metric] - lookup[(b, seed)][metric] for seed in seeds])
            interval = np.quantile(difference[bootstrap].mean(axis=1), [.025, .975])
            output.append({"comparison": group, "model_a": a, "model_b": b, "metric": metric,
                           "n_seed_pairs": len(seeds), "delta_mean": float(difference.mean()),
                           "delta_std": float(difference.std(ddof=1)) if len(seeds) > 1 else 0.,
                           "bootstrap_seed_ci95_low": float(interval[0]), "bootstrap_seed_ci95_high": float(interval[1]),
                           "wins_a": int((difference > 1e-8).sum()), "ties": int((abs(difference) <= 1e-8).sum()),
                           "wins_b": int((difference < -1e-8).sum())})
    return output


def save_figures(summary, output):
    lookup = {r["model"]: r for r in summary}
    colors = {"phase": "#6654CB", "schmidt": "#178A78"}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, metric, title in zip(axes, ("f1", "pr_auc"), ("Test F1", "Test PR-AUC (average precision)")):
        for offset, encoding, upload, label in [(-.19, "phase", "each_layer", "Phase QPP: each-layer upload"),
                                               (.19, "schmidt", "once", "Schmidt-QPP: initial preparation")]:
            group = [lookup[config_id(encoding, b, upload)] for b in (16, 25)]
            heights = [r[f"{metric}_mean"] for r in group]
            errors = [r[f"{metric}_std"] for r in group]
            positions = np.arange(2) + offset
            ax.bar(positions, heights, width=.35, yerr=errors, capsize=4, color=colors[encoding], label=label)
            for x, y, error in zip(positions, heights, errors):
                ax.text(x, y + error + .018, f"{y:.4f}", ha="center", fontsize=10)
        ax.set_xticks([0, 1], ["16 parameters", "25 parameters"])
        ax.set_ylim(0, 1.04)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Shared normalized spectrum | two qubits, two variational layers", fontsize=13)
    fig.text(.5, .9, "Original upload routes; parameters/readout matched within each budget. Error bars: seed SD.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .88))
    fig.savefig(output / "parameter_matched_main.png", dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True)
    for row, upload in enumerate(("once", "each_layer")):
        for col, metric in enumerate(("f1", "pr_auc")):
            ax = axes[row, col]
            for encoding in ("phase", "schmidt"):
                group = [lookup[config_id(encoding, b, upload)] for b in (16, 25)]
                ax.errorbar([16, 25], [r[f"{metric}_mean"] for r in group],
                            yerr=[r[f"{metric}_std"] for r in group], marker="o" if encoding == "phase" else "s",
                            linestyle="--" if encoding == "phase" else "-", color=colors[encoding],
                            capsize=4, linewidth=2, label=encoding)
            ax.set_title(f"{'Single initial upload' if upload == 'once' else 'Each-layer unitary upload'} | {metric.upper()}")
            ax.set_xticks([16, 25])
            ax.set_xlim(14, 27)
            ax.set_ylim(.75, 1.)
            ax.grid(alpha=.25)
            ax.legend(frameon=False)
            ax.set_xlabel("Trainable parameters")
    fig.suptitle("Upload-schedule-matched controls (zoomed score axis: 0.75-1.00)")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output / "parameter_matched_upload_controls.png", dpi=220)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=ROOT / "data/feature_dataset_extended.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/phase_schmidt_parameter_matched")
    parser.add_argument("--seeds", default="17,29,41,53,67,79,97,113,131,149")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=.01)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.seeds = [int(x) for x in args.seeds.split(",")]
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be a nonempty list of unique integers")
    if min(args.epochs, args.batch_size, args.threads, args.learning_rate) <= 0:
        parser.error("Epochs, batch size, threads and learning rate must be positive")
    if args.smoke:
        args.seeds = args.seeds[:1]
        args.epochs = min(args.epochs, 2)
        args.output_dir = args.output_dir.with_name(args.output_dir.name + "_smoke")
    return args


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty run directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, audit = load_data(args.data_path, args.smoke)
    configs = list(itertools.product(("phase", "schmidt"), (16, 25), ("once", "each_layer")))
    protocol = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "clean patch binary corner/junction classification; normalized-spectrum information matched",
        "data_path": str(args.data_path.resolve()), "dataset_sha256": sha256(args.data_path),
        "dataset_audit": audit, "source_image_disjoint": True,
        "configuration_count": len(configs), "seeds": args.seeds, "smoke": args.smoke,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "optimizer": "Adam, default betas/epsilon, no weight decay", "device": "cpu", "threads": args.threads,
        "loss": "BCEWithLogitsLoss; pos_weight = negatives/positives on training data",
        "checkpoint": "max validation average precision; exact ties broken by smaller validation weighted BCE",
        "threshold": "exact best F1 on validation probabilities; lowest threshold wins a tie; frozen for test",
        "training_budget": "fixed epochs and identical minibatch orders; no early stopping or test tuning",
        "initialization": "paired 0.05*N(0,1) circuit angles and head weights, zero bias; 16p head nested in 25p head",
        "input": "mu=lambda/sum(lambda); zero-energy <=1e-8 maps to [1,0]; no total energy, no fitted normalization",
        "phase_angles": "phi_j=pi*mu_j, injective input interval, no clipping; differs from original standardized raw lambda phase model",
        "schmidt_upload": "Ry(2*atan2(sqrt(mu2),sqrt(mu1))) on q0 then CNOT(0,1); no reset on repeated upload",
        "main_routes": "phase each_layer versus schmidt once, each at 16/25 parameters",
        "controls": "phase versus schmidt with matched once and matched each_layer schedules",
        "interpretation": "25-16 changes readout dimension, not variational depth; gate and measurement budgets not fully matched",
        "uncertainty": "sample SD across training seeds; paired percentile bootstrap conditional on fixed test images",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "source_sha256": {str(Path(__file__).relative_to(ROOT)): sha256(__file__),
                          "qpp_corner_qnn_github_package/src/qpp_corner/matched_encoding.py": sha256(ROOT / "qpp_corner_qnn_github_package/src/qpp_corner/matched_encoding.py")},
        "resources": {config_id(e, b, u): MatchedSpectrumQNN(e, b, u).resource_counts() for e, b, u in configs},
    }
    write_json(args.output_dir / "protocol.json", protocol)
    np.savez_compressed(args.output_dir / "shared_inputs.npz", **{
        f"{split}_{name}": array for split, arrays in data.items()
        for name, array in zip(("mu", "labels", "image_ids"), arrays)
    })
    trained = []
    for seed in args.seeds:
        for encoding, budget, upload in configs:
            name = config_id(encoding, budget, upload)
            print(f"TRAIN seed={seed} {name}", flush=True)
            model = MatchedSpectrumQNN(encoding, budget, upload, seed=seed)
            assert sum(p.numel() for p in model.parameters()) == budget
            directory = args.output_dir / "runs" / f"seed_{seed}" / name
            info = train_one(model, data, args, seed, directory)
            trained.append({"seed": seed, "model": name, "encoding": encoding, "parameters": budget, "upload": upload, **info})
            print(f"  best_epoch={info['best_epoch']} val_AP={info['validation_pr_auc']:.6f} seconds={info['training_seconds']:.1f}", flush=True)
    # Only now evaluate test: all model training and validation decisions are complete.
    test_x, test_y, _ = data["test"]
    rows = []
    for info in trained:
        directory = args.output_dir / "runs" / f"seed_{info['seed']}" / info["model"]
        checkpoint = torch.load(directory / "best_model.pt", weights_only=True, map_location="cpu")
        model = MatchedSpectrumQNN(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        _, scores = evaluate(model, torch.from_numpy(test_x))
        row = {**info, **metrics(test_y, scores, info["threshold"])}
        rows.append(row)
        np.savez_compressed(directory / "test_predictions.npz", labels=test_y, scores=scores,
                            predictions=(scores >= info["threshold"]).astype(np.int64))
    summary = summarize(rows)
    differences = paired_statistics(rows)
    write_csv(args.output_dir / "raw_results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_differences.csv", differences)
    write_json(args.output_dir / "results.json", {"raw": rows, "summary": summary, "paired_differences": differences})
    save_figures(summary, args.output_dir)
    protocol.update(status="complete", elapsed_seconds=time.perf_counter() - started,
                    completed_models=len(rows), dataset_unchanged=sha256(args.data_path) == protocol["dataset_sha256"])
    write_json(args.output_dir / "protocol.json", protocol)
    for row in summary:
        print(f"{row['model']}: F1={row['f1_mean']:.6f} +/- {row['f1_std']:.6f}; AP={row['pr_auc_mean']:.6f} +/- {row['pr_auc_std']:.6f}", flush=True)
    print(f"COMPLETE: {args.output_dir}; {protocol['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    run(parse_args())
