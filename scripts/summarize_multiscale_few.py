"""Verify F1 from per-image counts; compare matched cohorts at each noise level."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_multiscale_psqr_gaussian import SIGMAS, NAMES, read_csv, base, plt


def audit(out):
    meta = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete":
        raise ValueError("Evaluation incomplete")
    records = read_csv(out/"checkpoints.csv")
    keys = [(d, m) for d in meta["dims"] for group in base.groups(d) for m in group]
    expected = [(d, m, g, s) for d, m in keys for g in range(1, 6) for s in meta["seeds"]]
    assert [(int(r["d"]), r["model"], int(r["cohort"]), int(r["seed"])) for r in records] == expected
    with np.load(out/"by_image.npz") as a:
        tp, pos = a["counts"].astype(float).transpose(3, 0, 1, 2)
        denominator = pos + a["positives"]
    view_f1 = 2*tp.sum(-1)/denominator.sum(-1)
    raw = read_csv(out/"raw.csv")
    assert len(raw) == view_f1.size == meta["records"]
    np.testing.assert_allclose(view_f1.ravel(), [float(r["f1"]) for r in raw], atol=1e-12, rtol=0)
    ap = np.array([float(r["pr_auc"]) for r in raw]).reshape(view_f1.shape)
    view_names = np.array([name for name, rep in meta["views"]])
    conditions = list(dict.fromkeys(view_names))
    assert conditions[:len(SIGMAS)] == ["clean"]+[f"gaussian_{s:.2f}" for s in SIGMAS[1:]]
    # Shape: condition x model x training cohort x training seed x metric.
    metrics = np.stack((view_f1, ap), -1).reshape(len(view_names), len(keys), 5, -1, 2)
    avg = np.stack([metrics[view_names == c].mean(0) for c in conditions])
    area = np.trapezoid(avg[:len(SIGMAS)], x=SIGMAS, axis=0)/(SIGMAS[-1]-SIGMAS[0])
    avg = np.concatenate((avg, area[None]))
    conditions.append("gaussian_mean")
    return conditions, keys, avg


def summarize(conditions, keys, avg, out):
    rows, ranking, pairs = [], [], []
    main = [keys.index((16, name)) for name in NAMES]
    for cond, values in zip(conditions, avg):
        group_avg = values.mean(2)
        means = group_avg.mean(1)
        for rank, i in enumerate(np.argsort(-means[:, 0]), 1):
            d, model = keys[i]
            ranking.append(dict(condition=cond, rank=rank, d=d, model=model,
                                f1=means[i, 0], sd=group_avg[i, :, 0].std(ddof=1),
                                ap=means[i, 1], new_groups_f1=group_avg[i, 1:, 0].mean()))
            for j, group in enumerate(group_avg[i], 1):
                rows.append(dict(condition=cond, d=d, model=model, cohort=j, f1=group[0],
                                 seed_sd=values[i, j-1, :, 0].std(ddof=1), ap=group[1]))
        for idx in (0, 2):
            diff = group_avg[main[1], :, 0]-group_avg[main[idx], :, 0]
            pairs.append(dict(condition=cond, reference=NAMES[idx], full_minus_ref=diff.mean(),
                              wins=int((diff > 0).sum()), **{f"group{j}":v for j,v in enumerate(diff, 1)}))
    for name, records in (("ranking", ranking), ("cohorts", rows), ("paired", pairs)):
        base.write_csv(out/f"{name}.csv", records)


def plot(keys, avg, out):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.4, 5.7))
    x = np.asarray(SIGMAS)
    focus = [keys.index((16, name)) for name in NAMES]
    series = np.take(avg[:len(SIGMAS), ..., 0], focus, axis=1)
    styles = [("Single-scale Full PSQR", "#536480", "--", "o"),
              ("16D multiscale Full PSQR", "#007a78", "-", "o"),
              ("16D matrix MLP", "#c55b14", "-.", "^")]
    for ax, data, title in zip(axes, [series[:, :, 0], series.mean(3)],
                               ["Original 36 training images", "Mean across five disjoint 36-image subsets"]):
        for i, (label, color, ls, marker) in enumerate(styles):
            y, sd = data[:, i].mean(1), data[:, i].std(1, ddof=1)
            ax.fill_between(x, y-sd, y+sd, color=color, alpha=.12, lw=0)
            ax.plot(x, y, label=label, color=color, lw=2.2, ls=ls, marker=marker,
                    ms=4, markerfacecolor="white" if i == 0 else color)
        ax.grid(alpha=.2)
        ax.set(xlim=(-.005,.305), ylim=(.25,1.02), xticks=np.arange(0,.31,.05),
               yticks=np.arange(.3,1.01,.1), xlabel=r"Gaussian noise standard deviation $\sigma$")
        ax.set_title(title, fontsize=12, pad=10)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Fixed-threshold F1")
    fig.suptitle("Small-sample corner classification under Gaussian noise", fontsize=17, weight="bold", y=.96)
    fig.text(.5,.868,"900 training patches per run   /   1,500 shared test patches   /   5 training seeds   /   3 draws per nonzero noise level",
             ha="center", color="#475569", fontsize=10.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5,.069), fontsize=11)
    fig.text(.5,.036,"Bands: ±1 SD over training seeds (left) or subset means (right). All thresholds frozen on clean validation.",
             ha="center", color="#475569", fontsize=10)
    fig.subplots_adjust(top=.75, bottom=.252, left=.065, right=.98, wspace=.10)
    for ext in ("png", "svg"):
        fig.savefig(out/f"few_gaussian_f1.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=base.ROOT/"outputs/multiscale_psqr_few")
    out = p.parse_args().output
    c, k, values = audit(out)
    summarize(c, k, values, out)
    plot(k, values, out)
    print(f"Verified {len(k)} configurations, {len(c)} conditions including the interval mean.")
