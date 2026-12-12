"""Audit predictions, average noise repeats within seed and bootstrap paired images."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_phase_schmidt_matched_comparison import (
    select_threshold, metrics, write_csv, average_precision_score,
)


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(out):
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf8"))
    if protocol["status"] != "complete":
        raise RuntimeError("Run still incomplete")
    with np.load(out/"split.npz") as split:
        y, ids, val_y = (split[k] for k in ("test_labels", "test_ids", "val_labels"))
    image_ids, inverse = np.unique(ids, return_inverse=True)
    n = len(image_ids)
    draws = np.random.default_rng(9147).multinomial(n, np.ones(n)/n, size=2000)
    raw = rows(out/"raw.csv")
    records = {(int(r["d"]), r["budget"], r["model"], r["condition"],
                int(r["seed"]), int(r["repeat"])): r for r in raw}
    assert len(records) == len(raw) == protocol["test_rows"]
    per_fit = defaultdict(list)
    boot = defaultdict(list)
    audited = set()
    for folder in sorted(p.parent for p in out.glob("d*/*/*/models.csv")):
        d, budget = int(folder.parent.parent.name[1:]), folder.parent.name
        config = rows(folder/"models.csv")
        with np.load(folder/"selected.npz") as params:
            val, history = params["validation"], params["val_ap_history"]
        with np.load(folder/"predictions.npz") as test:
            scores = test["scores"]
        assert scores.shape == (len(protocol["views"]), len(config), len(y))
        for j, model in enumerate(config):
            threshold, val_f1 = select_threshold(val_y, val[j])
            assert threshold == float(model["threshold"]) and val_f1 == float(model["val_f1"])
            np.testing.assert_allclose(average_precision_score(val_y, val[j]), history[:, j].max(), atol=1e-12)
            seed = int(model["seed"])
            for (cond, rep), pred in zip(protocol["views"], scores[:, j]):
                key = d, budget, model["model"], cond
                run_id = (*key, seed, rep)
                assert run_id not in audited
                audited.add(run_id)
                row = records[run_id]
                assert row["threshold"] == model["threshold"]
                for name, value in metrics(y, pred, threshold).items():
                    assert abs(float(row[name]) - value) < 1e-12
                per_fit[(*key, seed)].append(row)
                positive = pred >= threshold
                tp = np.bincount(inverse, weights=positive*y, minlength=n)
                denom = np.bincount(inverse, weights=positive+y, minlength=n)
                boot[key].append(np.stack((2*tp, denom)))
    assert audited == set(records)
    assert len(audited) == protocol["fits"] * len(protocol["views"])
    stats = ["f1", "pr_auc", "precision", "recall"]
    seed_means = []
    grouped = defaultdict(list)
    for (*key, seed), group in per_fit.items():
        record = {k: group[0][k] for k in ("d", "budget", "model", "condition", "parameters")}
        record.update(seed=seed, n_views=len(group))
        record.update({k: np.mean([float(r[k]) for r in group]) for k in stats})
        seed_means.append(record)
        grouped[tuple(key)].append(record)
    write_csv(out/"seed_means.csv", seed_means)
    summary, samples = {}, {}
    for key, group in grouped.items():
        assert sorted(g["seed"] for g in group) == sorted(protocol["seeds"])
        record = {k: group[0][k] for k in ("d", "budget", "model", "condition", "parameters")}
        for stat in stats:
            values = [g[stat] for g in group]
            record[stat] = np.mean(values)
            record[stat+"_sd"] = np.std(values, ddof=1) if len(values) > 1 else 0.
        summary[key] = record
        numerator, denominator = np.einsum("ij,srj->ris", draws, np.stack(boot[key]))
        samples[key] = (numerator/denominator).mean(axis=1)
    write_csv(out/"summary.csv", list(summary.values()))
    pairs = []
    for key, row in summary.items():
        d, budget, model, cond = key
        if model not in ("spectral", "full"):
            continue
        refs = [(d, "side_only"), (d, "mlp_"+model)]
        if d > 2:
            refs += [(2, model), (d, "single_"+model)]
        if model == "full":
            refs.append((d, "spectral"))
        for ref_d, ref in refs:
            k = ref_d, budget, ref, cond
            lo, hi = np.quantile(samples[key]-samples[k], [.025, .975])
            pairs.append(dict(d=d, budget=budget, model=model, condition=cond,
                              ref_d=ref_d, reference=ref, delta_f1=row["f1"]-summary[k]["f1"],
                              ci_low=lo, ci_high=hi, delta_ap=row["pr_auc"]-summary[k]["pr_auc"]))
    write_csv(out/"paired.csv", pairs)
    print(f"Verified {len(raw)} test entries from {protocol['fits']} fits on {n} images.")
    return summary


def graph(summary, out):
    dims = [2, 4, 8, 16]
    models = {"spectral": ("Spectral PSQR", "#17499b", "o", "-"),
              "full": ("Full PSQR", "#078578", "s", "-"),
              "mlp_spectral": ("Spectral MLP", "#b45c0d", "^", "--"),
              "mlp_full": ("Matrix MLP", "#83448d", "D", "--")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (cond, title) in zip(axes, [("clean", "Clean"), ("gaussian_0.08", "Gaussian  σ = 0.08"),
                                        ("sp_0.03", "Salt & pepper  p = 0.03")]):
        for name, (label, color, marker, style) in models.items():
            series = [summary[d, "all", name, cond] for d in dims]
            ax.errorbar(np.arange(4), [r["f1"] for r in series], [r["f1_sd"] for r in series],
                        color=color, label=label, marker=marker, linestyle=style, capsize=3)
        ax.set_xticks(range(4), dims)
        ax.set_xlabel("PSD dimension")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlim(-.25, 3.25)
    axes[0].set_ylabel("Fixed-threshold F1")
    fig.suptitle("Multiscale corner classification  |  4,500 training patches", fontsize=15, y=.97)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="lower center",
               bbox_to_anchor=(.5,.06))
    fig.text(.5, .028, "Mean ± training-seed SD (n = 5); noisy scores averaged over three draws per seed. "
             "Panels use different y-axis ranges.", ha="center", color="#48546a", fontsize=9)
    fig.subplots_adjust(top=.79, left=.07, right=.985, bottom=.28, wspace=.28)
    fig.savefig(out/"comparison.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"outputs/multiscale_psqr")
    folder = parser.parse_args().output
    graph(summarize(folder), folder)
