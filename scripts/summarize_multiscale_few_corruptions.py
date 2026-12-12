"""Aggregate small-sample non-Gaussian sweeps. No model or threshold selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_multiscale_few_corruptions import DEFAULT_OUT, LEVELS, base, few, schedule
from summarize_multiscale_few import summarize, NAMES, plt

INTERVAL = "_mean"
PANELS = {
    "impulse": ("Salt and pepper", r"Corrupted pixel probability $p$"),
    "shot": ("Poisson shot noise", r"Inverse square root of peak counts $\alpha$"),
    "speckle": ("Multiplicative speckle", r"Multiplicative noise SD $s$"),
    "blur": ("Gaussian blur", r"Blur radius parameter $\sigma_b$ (pixels)"),
}


def read(out):
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    views = schedule(protocol["noise_seeds"])
    if views != list(map(tuple, protocol["views"])) or any(protocol["anchor_errors"].values()):
        raise ValueError("Corruption schedule or archived counts differ")
    rows = few.read_csv(out/"checkpoints.csv")
    keys = [(d, name) for d in base.DIMS for group in base.groups(d) for name in group]
    seeds = sorted({int(r["seed"]) for r in rows})
    order = [(d, name, g, s) for d, name in keys for g in range(1, 6) for s in seeds]
    if [(int(r["d"]), r["model"], int(r["cohort"]), int(r["seed"])) for r in rows] != order:
        raise ValueError("Unexpected checkpoint order")
    with np.load(out/"scores.npz") as saved:
        tp, pos = np.moveaxis(saved["counts"].astype(float), -1, 0)
        true = saved["positives"]
        ap = saved["ap"]
    if tp.shape != (len(views), len(rows), 60) or tp.shape[:2] != ap.shape:
        raise ValueError("Wrong model, test-image or prediction count")
    if not (np.all(tp <= true) and np.all(tp <= pos) and np.all(pos-tp <= 25-true)):
        raise ValueError("Inconsistent per-image counts")
    denom = pos+true
    f1 = (2*tp.sum(-1))/denom.sum(-1)
    if not (np.isfinite(ap).all() and np.all((0 <= ap) & (ap <= 1))):
        raise ValueError("Invalid AP")
    metrics = np.stack((f1, ap), axis=-1).reshape(len(views), len(keys), 5, len(seeds), 2)
    return views, keys, metrics, 2*tp, denom


def indices(views, kind):
    # One common clean anchor. A deterministic blur has no replicate multiplier.
    return [[0]] + [[j for j, (k, l, _) in enumerate(views) if (k, l) == (kind, level)]
                    for level in LEVELS[kind][1:]]


def curve_mean(values, levels):
    return np.trapezoid(values, x=levels, axis=0)/(levels[-1]-levels[0])


def image_bootstrap(views, keys, numerator, denominator, draws=2000):
    """Paired image resampling of interval F1, conditional on all models and noise."""
    n = denominator.shape[-1]
    weights = np.random.default_rng(9147).multinomial(n, np.ones(n)/n, size=draws)
    names = (*NAMES, "spectral", "side_only")
    width = numerator.shape[1]//len(keys)
    # F1 is recomputed for each replicate/model before any averaging.
    boot = np.empty((len(views), len(names), draws))
    for i, name in enumerate(names):
        start = keys.index((16, name))*width
        cols = slice(start, start+width)
        for j in range(0, draws, 250):
            w = weights[j:j+250].T
            top = numerator[:, cols] @ w
            bot = denominator[:, cols] @ w
            boot[:, i, j:j+250] = (top/bot).mean(1)
    rows = []
    for kind, levels in LEVELS.items():
        series = np.stack([boot[idx].mean(0) for idx in indices(views, kind)])
        averages = curve_mean(series, levels)
        for i, name in enumerate(names):
            if name != "full":
                lo, hi = np.quantile(averages[1]-averages[i], [.025, .975])
                rows.append(dict(kind=kind, reference=name, lower=lo, upper=hi))
    return rows


def aggregate(views, keys, metrics, out):
    conditions, scores, curves = ["clean"], [metrics[0]], {}
    for kind, levels in LEVELS.items():
        series = np.stack([metrics[idx].mean(axis=0) for idx in indices(views, kind)])
        curves[kind] = series
        for level, data in zip(levels[1:], series[1:]):
            conditions.append(f"{kind}_{level:g}")
            scores.append(data)
        conditions.append(kind+INTERVAL)
        scores.append(curve_mean(series, levels))
    summarize(conditions, keys, np.stack(scores), out)
    return curves


def draw(curves, keys, metric, out):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), sharey=True)
    styles = [("Single-scale Full PSQR", "#536480", "--", "o"),
              ("16D multiscale Full PSQR", "#007a78", "-", "o"),
              ("16D matrix MLP", "#c55b14", "-.", "^")]
    for ax, (kind, (title, xlabel)) in zip(axes.flat, PANELS.items()):
        levels = LEVELS[kind]
        for name, (label, color, style, point) in zip(NAMES, styles):
            values = curves[kind][:, keys.index((16, name)), :, :, metric].mean(-1)
            y, sd = values.mean(1), values.std(1, ddof=1)
            ax.fill_between(levels, y-sd, y+sd, color=color, alpha=.13, lw=0)
            ax.plot(levels, y, label=label, color=color, ls=style, lw=2.15,
                    marker=point, ms=4.6, markerfacecolor="white" if name == "single_full" else color)
        ax.set(ylim=(0, 1.02), xlabel=xlabel, xticks=np.linspace(0, levels[-1], 6 if kind == "impulse" else 7))
        ax.set_title(title, fontsize=13, pad=8)
        ax.margins(x=.025)
        ax.grid(alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    label = ["Fixed-threshold F1", "Average precision"][metric]
    for ax in axes[:, 0]:
        ax.set_ylabel(label, fontsize=11)
    fig.suptitle(f"Small-sample robustness beyond Gaussian noise   |   {label}", y=.97, fontsize=16, weight="bold")
    fig.text(.5,.911,"36 training images per subset   /   60 shared test images   /   5 training seeds   /   3 draws per nonzero random noise level",
             ha="center", color="#475569", fontsize=10.3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(.5,.052), fontsize=11)
    fig.text(.5,.024,"Bands: ±1 SD of five disjoint training-subset means. Independent severity scales across panels.",
             ha="center", color="#475569", fontsize=10)
    fig.subplots_adjust(top=.837, bottom=.20, left=.08, right=.97, wspace=.11, hspace=.46)
    for ext in ("png", "svg"):
        fig.savefig(out/f"few_{['f1','ap'][metric]}.{ext}", dpi=170)
    plt.close(fig)


def main(out):
    views, keys, values, numerator, denominator = read(out)
    series = aggregate(views, keys, values, out)
    intervals = image_bootstrap(views, keys, numerator, denominator)
    base.write_csv(out/"image_intervals.csv", intervals)
    for i in range(2):
        draw(series, keys, i, out)
    print(f"Verified {values[...,0].size} evaluations; ranked {len(keys)} configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    main(parser.parse_args().output)
