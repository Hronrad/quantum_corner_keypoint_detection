"""Redraw archived 5D/8D salt-and-pepper results without rerunning experiments.

The source contains clean-trained QNN/MLP curves, NOT noise-aware training
pairs. It contains no seed replicates, so no uncertainty bands are inferred.
Run with --help for paths and overwrite controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/qnn_improvement/noise_5d8d/saltpepper_sweep_5d8d.json"
COLORS = {"5D": "#7054BD", "8D": "#168777"}
SERIES = (("5D", "QNN"), ("5D", "MLP"), ("8D", "QNN"), ("8D", "MLP"))
LEVELS = np.array([0., .01, .02, .03, .05, .08, .10, .15])
STEMS = ("qnn_5d8d_saltpepper_comparison", "qnn_5d8d_saltpepper_f1")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> tuple[list, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) == 32, "Expected 32 archived rows"
    grouped = {}
    for dim, method in SERIES:
        selected = sorted(
            (r for r in rows if r["feature_dim"] == dim and r["method"] == method),
            key=lambda r: r["saltpepper_value"],
        )
        np.testing.assert_array_equal([r["saltpepper_value"] for r in selected], LEVELS)
        assert len({r["threshold"] for r in selected}) == 1, "Threshold must be frozen"
        expected_train = 4500 if method == "MLP" else {"5D": 160, "8D": 220}[dim]
        for row in selected:
            assert row["train_samples"] == expected_train
            assert row["test_samples"] == 1500
            for metric in ("precision", "recall", "f1", "pr_auc", "threshold"):
                assert np.isfinite(row[metric]) and 0 <= row[metric] <= 1
            precision, recall = row["precision"], row["recall"]
            expected_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
            np.testing.assert_allclose(row["f1"], expected_f1, rtol=0, atol=1e-12)
        grouped[dim, method] = selected
    # This statement appears in the standalone F1 figure's footnote.
    for dim in COLORS:
        assert all(m["pr_auc"] > q["pr_auc"] for m, q in zip(grouped[dim, "MLP"], grouped[dim, "QNN"]))
    return rows, grouped


def plot_metric(ax, grouped, metric: str):
    for dim, method in SERIES:
        values = [row[metric] for row in grouped[dim, method]]
        quantum = method == "QNN"
        ax.plot(
            LEVELS, values, color=COLORS[dim], lw=2.6,
            linestyle="-" if quantum else "--", marker="D" if quantum else "o",
            markersize=6.2, markerfacecolor=COLORS[dim] if quantum else "white",
            markeredgewidth=1.5, label=f"{dim} {method}", zorder=3 if quantum else 2,
        )
    ax.set_xlim(-.003, .153)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, .025, .05, .075, .10, .125, .15])
    ax.set_xticklabels(["0.000", "0.025", "0.050", "0.075", "0.100", "0.125", "0.150"])
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel(r"Salt-and-pepper corruption probability $p$ (total salt + pepper)", labelpad=8)
    ax.set_ylabel("F1" if metric == "f1" else "PR-AUC (average precision)", labelpad=9)
    ax.set_title("Fixed-threshold F1" if metric == "f1" else "Threshold-independent PR-AUC", pad=12)
    ax.grid(alpha=.18, color="#8E9299", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(grouped, f1_only: bool = False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.titlesize": 16, "axes.labelsize": 11.5,
        "axes.linewidth": .9, "svg.fonttype": "path",
        "svg.hashsalt": "5d8d-saltpepper-redraw",
    })
    fig, axes_grid = plt.subplots(1, 1 if f1_only else 2, figsize=(9.8 if f1_only else 16, 6.6), squeeze=False)
    axes = axes_grid[0]
    fig.subplots_adjust(left=.10 if f1_only else .055, right=.975, bottom=.30, top=.77, wspace=.22)
    fig.suptitle("Salt-and-pepper robustness: 5D/8D QNN and MLP", fontsize=18 if f1_only else 21, y=.975)
    fig.text(.5, .905, "Clean-trained models; clean-validation thresholds frozen across noise levels.",
             ha="center", fontsize=11.3 if f1_only else 13, color="#566171")
    metrics = ["f1"] if f1_only else ["f1", "pr_auc"]
    for ax, metric in zip(axes, metrics):
        plot_metric(ax, grouped, metric)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.5, .16), ncol=2,
               frameon=False, fontsize=12.5, columnspacing=3.2, handlelength=2.6)
    fig.text(.5, .079, "Training samples: 5D QNN 160; 8D QNN 220; each MLP 4,500. Not sample-matched.",
             ha="center", fontsize=9.7 if f1_only else 10.5, color="#566171")
    fig.text(.5, .045, "Source: archived 5D/8D salt-and-pepper sweep; single-run results, no uncertainty bands.",
             ha="center", fontsize=9.5 if f1_only else 10.3, color="#566171")
    if f1_only:
        fig.text(.5, .012, "MLP has higher PR-AUC at the tested noise levels; see the companion two-panel figure.",
                 ha="center", fontsize=9.3, color="#566171")
    return fig, axes, metrics


def verify_figure(fig, axes, metrics, grouped):
    """Check plotted values, no invented bands, and all text inside the canvas."""
    records = []
    for ax, metric in zip(axes, metrics):
        assert len(ax.lines) == 4 and not ax.collections and not ax.patches
        for line, (dim, method) in zip(ax.lines, SERIES):
            expected = [row[metric] for row in grouped[dim, method]]
            np.testing.assert_array_equal(line.get_xdata(), LEVELS)
            np.testing.assert_array_equal(line.get_ydata(), expected)
            records.append({"feature_dim": dim, "method": method, "metric": metric, "x": LEVELS.tolist(), "y": expected})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in axes:
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    for artist in [*texts, *fig.legends]:
        bbox = artist.get_window_extent(renderer)
        assert bbox.x0 >= 0 and bbox.y0 >= 0 and bbox.x1 <= fig.bbox.width and bbox.y1 <= fig.bbox.height, f"Clipped annotation: {artist}"
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--outdir", type=Path, default=ROOT / "docs")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/qnn_5d8d_saltpepper_figure/figure_source.json")
    parser.add_argument("--replace", action="store_true", help="Allow overwriting this script's existing figure outputs")
    args = parser.parse_args()
    targets = [args.outdir / f"{stem}.{ext}" for stem in STEMS for ext in ("png", "svg")] + [args.manifest]
    if not args.replace:
        for path in targets:
            if path.exists():
                raise FileExistsError(f"Output exists; inspect it before using --replace: {path}")
    rows, grouped = load_rows(args.source)
    manifest = {
        "source": str(args.source.resolve()), "source_sha256": digest(args.source),
        "generator": str(Path(__file__).resolve()), "generator_sha256": digest(Path(__file__)),
        "training": "Clean-trained QNN and same-feature MLP; not noise-aware-training pairs.",
        "threshold_protocol": "Selected on clean validation per model, frozen for every noise level.",
        "noise_probability": "Total corruption p; salt probability p/2 and pepper probability p/2.",
        "pr_auc_definition": "Average precision (not trapezoidal PR area).",
        "limitations": ["Single archived run; no seed uncertainty available.", "Training sample counts differ: 5D QNN 160, 8D QNN 220, each MLP 4500.", "No interpolation beyond observed points, no extrapolation, no new experiments."],
        "raw_source_rows": rows, "figures": {},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    for stem, f1_only in zip(STEMS, (False, True)):
        fig, axes, metrics = draw(grouped, f1_only)
        records = verify_figure(fig, axes, metrics, grouped)
        outputs = []
        for ext in ("png", "svg"):
            output = args.outdir / f"{stem}.{ext}"
            fig.savefig(output, dpi=300, facecolor="white")
            outputs.append({"path": str(output.resolve()), "sha256": digest(output)})
            print(output)
        manifest["figures"][stem] = {"plotted_series": records, "outputs": outputs}
        plt.close(fig)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.manifest)
    print("Verified: all plotted values equal source rows; no uncertainty bands or clipped annotations.")


if __name__ == "__main__":
    main()
