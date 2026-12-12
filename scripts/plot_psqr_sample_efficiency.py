"""Plot measured learning curves and fixed-budget contrasts from summary.csv."""
import argparse
from pathlib import Path

import numpy as np

from summarize_psqr_sample_efficiency import KINDS, LABELS, PCTS, crossings, exp, plt, read_csv

TEAL, ORANGE = "#00786c", "#c85113"
BLUE, PURPLE = "#1c59aa", "#8234a5"
INK, MUTED = "#152c40", "#4e6376"


def panel(rows, step, kind):
    subset = [r for r in rows if int(r["steps"]) == step and r["kind"] == kind]
    if tuple(int(r["percent"]) for r in subset) != PCTS:
        raise ValueError(f"Incomplete ratio grid: {step} {kind}")
    return {key: np.array([float(r[key]) for r in subset])
            for key in ("psqr", "mlp", "difference", "low", "high", "psqr_ap", "mlp_ap")}


def draw(ax, rows, kind, mode, step):
    data = panel(rows, step, kind)
    if mode == "gap":
        ax.axhline(0, color="#647887", lw=1.1)
        for n, color, style in [(1200, BLUE, "o-"), (240, PURPLE, "s--")]:
            values = panel(rows, n, kind)
            ax.plot(PCTS, values["difference"], style, lw=2, color=color, ms=5, label=f"{n:,} updates")
            ax.fill_between(PCTS, values["low"], values["high"], color=color, alpha=.12, lw=0)
        return
    suffix = "" if mode == "f1" else "_ap"
    ps, mlp = data["psqr"+suffix], data["mlp"+suffix]
    ax.plot(PCTS, ps, "o-", color=TEAL, lw=2.3, ms=5.5, label="16D Full PSQR")
    ax.plot(PCTS, mlp, "s--", color=ORANGE, lw=2.1, ms=5, label="16D matrix MLP")
    if kind != "clean" and mode == "f1":
        for root in crossings(PCTS, data["difference"]):
            x = root["estimate"]
            y = np.interp(x, PCTS, ps)
            ax.axvline(x, color="#83939e", ls=":", lw=1.3, zorder=0)
            ax.scatter(x, y, s=68, facecolor="none", edgecolor=INK, lw=1.35, zorder=4)
            left = x < 50
            ax.text(x+(2 if left else -2), .95, f"≈{x:.1f}%", transform=ax.get_xaxis_transform(),
                    ha="left" if left else "right", va="top", color=INK, fontsize=10.5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))


def plot(out, rows, mode="f1", step=1200):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.subplots_adjust(left=.075, right=.983, top=.805, bottom=.155, wspace=.245, hspace=.43)
    titles = {"gap": "How the F1 gap changes with training time",
              "f1": f"Sample efficiency at {step:,} updates",
              "ap": f"Average precision at {step:,} updates"}
    axis = {"gap": "ΔF1 (PSQR − MLP)", "f1": "Fixed-threshold F1", "ap": "Average precision"}
    fig.text(.034, .94, titles[mode], fontsize=21, weight="bold", color=INK)
    for i, (ax, kind, label) in enumerate(zip(axes.flat, KINDS, LABELS)):
        draw(ax, rows, kind, mode, step)
        ax.set_title(label, fontsize=13, weight="bold", loc="left", color=INK, pad=10)
        ax.set_xlim(2, 103)
        ax.set_xticks(PCTS)
        ax.margins(y=.16)
        if mode != "gap":
            lo, hi = ax.get_ylim()
            top = .11*(hi-lo) if mode == "f1" and kind != "clean" else 0
            ax.set_ylim(max(0, lo), min(1, hi+top))
        if i % 3 == 0:
            ax.set_ylabel(axis[mode], color=INK, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a4b4bd")
        ax.tick_params(labelsize=10, colors=MUTED, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ea", lw=.8)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=2,
               frameon=False, bbox_to_anchor=(.989, .99), fontsize=12)
    note = {"gap": "Positive values favor PSQR. Bands: paired 95% test-image bootstrap intervals, conditional on the fitted models.",
            "f1": "Dots and squares are measured means. Rings indicate linearly interpolated crossings for the five perturbations.",
            "ap": "AP measures ranking without a fixed decision threshold. Higher values are better."}
    fig.text(.034, .89, note[mode], color=MUTED, fontsize=12)
    fig.text(.52, .082, "Training images used (% of 180)", color=INK, fontsize=13, ha="center")
    fig.text(.52, .028, "Each perturbation is averaged over its severity range. Clean is a single reference. "
             "Vertical scales vary by panel.", ha="center", fontsize=11, color=MUTED)
    stem = "step_sensitivity" if mode == "gap" else f"efficiency_{mode}_{step}"
    for extension in ["png", "svg"]:
        fig.savefig(out/f"{stem}.{extension}", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=exp.OUT)
    folder = parser.parse_args().output
    summary = read_csv(folder/"summary.csv")
    for budget in exp.STEPS:
        plot(folder, summary, "f1", budget)
    plot(folder, summary, "gap")
    plot(folder, summary, "ap")
