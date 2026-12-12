"""Replay the frozen full-data, 8-qubit PSQR pair and matrix MLP on Gaussian noise."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import run_multiscale_psqr as base
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("single_full", "full", "mlp_full")
SIGMAS = tuple(i / 100 for i in range(31))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_bank(folder, names, protocol, val_y, device):
    """Select by model AND seed: d16/all/spectral holds five quantum branches."""
    seeds = protocol["seeds"]
    rows = read_csv(folder/"models.csv")
    index = {(row["model"], int(row["seed"])): i for i, row in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("Duplicate run ID")
    selected = [index[name, seed] for name in names for seed in seeds]
    model = base.make_model(names, 16, seeds, 138 if names[0] == "mlp_full" else 258)
    count = sum(p.numel() for p in model.parameters()) // len(selected)
    with np.load(folder/"selected.npz") as saved, torch.no_grad():
        for key, p in model.named_parameters():
            p.copy_(torch.from_numpy(saved[key][selected]))
        for i in selected:
            threshold, _ = base.select_threshold(val_y, saved["validation"][i])
            if threshold != float(rows[i]["threshold"]) or count != int(rows[i]["parameters"]):
                raise ValueError("Threshold or parameter count differs from archive")
    with np.load(folder/"predictions.npz") as saved:
        anchors = saved["scores"][:, selected]
    return model.eval().to(device), [rows[i] for i in selected], anchors


def sweep(archive, data_path, device):
    protocol = json.loads((archive/"protocol.json").read_text(encoding="utf-8"))
    if protocol["status"] != "complete" or protocol["smoke"]:
        raise ValueError("Expected completed non-smoke reference")
    if base.sha256(data_path) != protocol["data_sha256"]:
        raise ValueError("Dataset differs from reference")
    data, images, audit, _ = base.load_dataset(data_path, False)
    if audit != protocol["splits"]:
        raise ValueError("Reference split mismatch")
    test = data["test"]
    with np.load(archive/"split.npz") as split:
        for field in ("ids", "centers", "labels"):
            np.testing.assert_array_equal(test[field], split["test_"+field])
    seeds = protocol["seeds"]
    views = {tuple(v): i for i, v in enumerate(protocol["views"])}
    reps = [r for c, r in views if c == "gaussian_0.04"]
    if len(seeds) != 5 or len(reps) != 3 or reps != [r for c, r in views if c == "gaussian_0.08"]:
        raise ValueError("Expected five seeds and three paired Gaussian replicates")
    banks, records, anchors, hashes = [], [], [], {}
    for group, names in (("spectral", NAMES[:2]), ("mlp_full", NAMES[2:])):
        folder = archive/"d16"/"all"/group
        model, info, pred = load_bank(folder, names, protocol, data["val"]["labels"], device)
        banks.append((names, model))
        records.extend(info)
        anchors.append(pred)
        for file in ("models.csv", "selected.npz", "predictions.npz"):
            hashes[f"{group}/{file}"] = base.sha256(folder/file)
    anchors = np.concatenate(anchors, axis=1)
    cutoffs = np.array([float(r["threshold"]) for r in records])
    predictions, raw, checked = [], [], []
    for sigma in SIGMAS:
        cond = f"gaussian_{sigma:.2f}" if sigma else "clean"
        for rep in (reps if sigma else [0]):
            patches = base.patches_for(images, test, cond, rep)
            gram = base.tensors(patches)
            desc, one = base.describe(gram, 16), base.describe(gram, 2)
            probs = np.concatenate([
                base.scores(model, torch.as_tensor(base.pack(names, desc, one), device=device),
                            len(seeds), protocol["batch"]) for names, model in banks
            ])
            if not np.isfinite(probs).all():
                raise ValueError("Non-finite probabilities")
            if (cond, rep) in views:
                old = anchors[views[cond, rep]]
                np.testing.assert_allclose(probs, old, atol=2e-6, rtol=0)
                np.testing.assert_array_equal(probs >= cutoffs[:, None], old >= cutoffs[:, None])
                checked.append(dict(sigma=sigma, repeat=rep, max_probability_error=float(abs(probs-old).max())))
            predictions.append(probs)
            for rec, threshold, prob in zip(records, cutoffs, probs):
                raw.append(dict(sigma=sigma, repeat=rep, model=rec["model"], seed=int(rec["seed"]),
                                threshold=threshold, **base.metrics(test["labels"], prob, threshold)))
        print(f"Evaluated sigma={sigma:.2f}", flush=True)
    meta = dict(device=device, data_sha256=protocol["data_sha256"], seeds=seeds, noise_seeds=reps,
                sigmas=SIGMAS, models=NAMES, budget="all", anchor_checks=checked,
                checkpoints=hashes, script_sha256=base.sha256(__file__),
                layout="scores[view, model * n_seeds + seed_index, test_candidate]; order in raw.csv",
                bootstrap="2000 paired test-image resamples, seed 9147, fixed trained models and noise")
    return raw, np.stack(predictions), test, cutoffs, meta

def aggregate(raw, predictions, test, cutoffs, meta):
    """F1 per view first, then mean over repeats within each training seed."""
    ns = len(meta["seeds"])
    nr = len(meta["noise_seeds"])
    y = test["labels"]
    _, inv = np.unique(test["ids"], return_inverse=True)
    n = int(inv.max()+1)
    draws = np.random.default_rng(9147).multinomial(n, np.ones(n)/n, size=2000)
    by_image = np.eye(n)[inv]
    summary, per_seed, comparisons, boots = [], [], [], []
    offset = 0
    for sigma in SIGMAS:
        count = nr if sigma else 1
        # Denominator = number of true positives in the labels + positive predictions.
        pos = predictions[offset:offset+count] >= cutoffs[None, :, None]
        offset += count
        numer = (2*pos*y) @ by_image
        denom = (pos+y) @ by_image
        f1 = (numer.sum(-1)/denom.sum(-1)).mean(0).reshape(len(NAMES), ns)
        boot = ((numer @ draws.T)/(denom @ draws.T)).mean(0).reshape(len(NAMES), ns, -1).mean(1)
        boots.append(boot)
        row = {"sigma": sigma}
        for i, name in enumerate(NAMES):
            row[name] = f1[i].mean()
            row[name+"_sd"] = f1[i].std(ddof=1)
            for seed, score in zip(meta["seeds"], f1[i]):
                values = [r["f1"] for r in raw if (r["sigma"], r["model"], r["seed"]) == (sigma, name, seed)]
                if len(values) != count or abs(np.mean(values)-score) > 1e-12:
                    raise ValueError("Mismatch in candidate-level vs per-seed F1")
                per_seed.append(dict(sigma=sigma, model=name, seed=seed, repeats=count, f1=score))
        for ref in (0, 2):
            lo, hi = np.quantile(boot[1]-boot[ref], [.025, .975])
            comparisons.append(dict(sigma=sigma, reference=NAMES[ref], full_minus_ref=row["full"]-row[NAMES[ref]],
                                    lower_95=lo, upper_95=hi, wins=int(np.sum(f1[1]>f1[ref]))))
        summary.append(row)
    # Integrate F1 over the tested sigma interval, then divide by its length.
    weights = np.ones(len(SIGMAS))
    weights[[0, -1]] = .5
    area = np.average([[r[name] for name in NAMES] for r in summary], axis=0, weights=weights)
    boot_area = np.average(boots, axis=0, weights=weights)
    meta["mean_curve_f1"] = dict(zip(NAMES, area.tolist()))
    meta["mean_curve_f1_delta_ci95"] = {
        NAMES[i]: np.quantile(boot_area[1]-boot_area[i], [.025, .975]).tolist() for i in (0, 2)
    }
    return summary, per_seed, comparisons


def plot(rows, out):
    fig, ax = plt.subplots(figsize=(10.4, 5.9))
    styles = [("Single-scale Full PSQR", "#546177", "o", "--"),
              ("16D multiscale Full PSQR", "#006f85", "o", "-"),
              ("16D matrix MLP", "#c35616", "^", "-.")]
    x = np.array([r["sigma"] for r in rows])
    for name, (label, color, marker, style) in zip(NAMES, styles):
        y = np.array([r[name] for r in rows])
        sd = np.array([r[name+"_sd"] for r in rows])
        ax.fill_between(x, y-sd, y+sd, color=color, alpha=.12, linewidth=0)
        ax.plot(x, y, label=label, color=color, lw=2.35, ls=style, marker=marker,
                ms=4.7, markerfacecolor="white" if name == "single_full" else color)
    ax.set(xlim=(-.004, .304), ylim=(0, 1.01), xticks=np.arange(0,.31,.025),
           xlabel=r"Gaussian noise standard deviation  $\sigma$", ylabel="Fixed-threshold F1")
    ax.xaxis.set_major_formatter("{x:.3f}")
    ax.grid(alpha=.21)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10.5)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.legend(loc="lower left", ncol=3, fontsize=10.7, frameon=False, handlelength=2.8)
    fig.text(.085,.929,"Corner classification under Gaussian noise", fontsize=18, weight="bold")
    fig.text(.085,.874,"Clean training  /  1,500 test patches  /  8 qubits and 97 parameters per PSQR  /  561-parameter MLP",
             color="#43576a", fontsize=10.5)
    fig.text(.085,.038,"Bands: ±1 SD across 5 training seeds after averaging 3 noise draws per nonzero level. Thresholds frozen on clean validation.",
             color="#43576a", fontsize=9.2)
    fig.subplots_adjust(left=.085, right=.967, top=.827, bottom=.19)
    for ext in ("png", "svg"):
        fig.savefig(out/f"gaussian_f1.{ext}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=base.ROOT/"outputs/multiscale_psqr")
    parser.add_argument("--data", type=Path, default=base.ROOT/"data/feature_dataset_extended.npz")
    parser.add_argument("--output", type=Path, default=base.ROOT/"outputs/multiscale_psqr_gaussian")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output directory.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw, pred, test, cutoffs, meta = sweep(args.archive, args.data, args.device)
    summary, seeds, pairs = aggregate(raw, pred, test, cutoffs, meta)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("raw", raw), ("summary", summary), ("seed_means", seeds), ("paired", pairs)):
        base.write_csv(out/f"{name}.csv", rows)
    np.savez_compressed(out/"predictions.npz", scores=pred, thresholds=cutoffs,
                        labels=test["labels"], image_ids=test["ids"])
    base.write_json(out/"protocol.json", meta)
    plot(summary, out)
    print(f"Verified {len(raw)} comparisons. Mean curve F1: {meta['mean_curve_f1']}")


if __name__ == "__main__":
    main()
