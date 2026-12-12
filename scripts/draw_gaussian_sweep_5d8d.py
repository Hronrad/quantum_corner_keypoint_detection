"""Plot archived 5D/8D Gaussian-noise F1 values; no training or new tests.

Only sigma = 0, 0.04 and 0.08 were measured in this archive. Connecting
segments are visual guides, not additional observations or fitted curves.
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
SOURCE = ROOT / "outputs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison.json"
CASES = ("clean", "gaussian_0.04", "gaussian_0.08")
SIGMAS = np.array([0.0, 0.04, 0.08])
# Match the palette and series order of saltpepper_sweep_5d8d.png.
SERIES = (("5D", "QNN", "#1f77b4"), ("5D", "MLP", "#ff7f0e"),
          ("8D", "QNN", "#2ca02c"), ("8D", "MLP", "#d62728"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_series():
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    grouped = {}
    for dim, method, _ in SERIES:
        rows = []
        for case in CASES:
            matches = [r for r in payload if
                       (r["feature_dim"], r["method"], r["case"]) == (dim, method, case)]
            assert len(matches) == 1, (dim, method, case)
            row = matches[0]
            expected_train = 4500 if method == "MLP" else {"5D": 160, "8D": 220}[dim]
            assert row["train_samples"] == expected_train
            assert row["test_samples"] == 1500
            for key in ("precision", "recall", "f1", "pr_auc", "threshold"):
                assert np.isfinite(row[key]) and 0 <= row[key] <= 1
            expected_f1 = 2 * row["precision"] * row["recall"] / (row["precision"] + row["recall"])
            np.testing.assert_allclose(row["f1"], expected_f1, rtol=0, atol=1e-12)
            rows.append(row)
        assert len({r["threshold"] for r in rows}) == 1, "Threshold must stay frozen."
        grouped[dim, method] = rows
    return grouped


def draw(grouped):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                         "axes.labelsize": 15, "svg.fonttype": "path",
                         "svg.hashsalt": "archived-gaussian-5d8d-f1"})
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(left=.10, right=.97, bottom=.26, top=.83)
    fig.suptitle("F1 under increasing Gaussian noise", fontsize=21, y=.962)
    fig.text(.5, .898, "5D / 8D QNN versus MLP | Clean-trained, fixed clean-validation thresholds",
             ha="center", fontsize=11.5, color="#566171")
    records = []
    for dim, method, color in SERIES:
        values = [r["f1"] for r in grouped[dim, method]]
        line, = ax.plot(SIGMAS, values, "o-", color=color, linewidth=2.5,
                        markersize=7, label=f"{dim} {method}")
        np.testing.assert_array_equal(line.get_xdata(), SIGMAS)
        np.testing.assert_array_equal(line.get_ydata(), values)
        records.append({"feature_dim": dim, "method": method,
                        "sigma": SIGMAS.tolist(), "f1": values})
    ax.set_xlabel(r"Gaussian noise standard deviation $\sigma$", labelpad=10)
    ax.set_ylabel("F1")
    ax.set_xlim(-.003, .083)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(np.arange(0, .081, .02))
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.grid(True, alpha=.24)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="lower left", frameon=True, fontsize=12)
    footnotes = [
        "Only three measured levels: 0 (clean), 0.04, 0.08. Lines guide the eye; no intermediate tests.",
        "Archived single-run results; no retraining. Noise is added to images in [0, 1], then clipped.",
        "Train: 5D QNN 160 / 8D QNN 220 / each MLP 4,500; test: 1,500 patches. Not sample-matched.",
        "Source: outputs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison.json",
    ]
    for y, note in zip((.143, .105, .067, .029), footnotes):
        fig.text(.5, y, note, ha="center", color="#566171", fontsize=9.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [*fig.texts, ax.xaxis.label, ax.yaxis.label, legend,
               *ax.get_xticklabels(), *ax.get_yticklabels()]
    for artist in artists:
        box = artist.get_window_extent(renderer)
        assert (box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width
                and box.y1 <= fig.bbox.height), f"Clipped text: {artist}"
    assert len(ax.lines) == 4 and not ax.collections
    return fig, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "docs")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "outputs/gaussian_sweep_5d8d_figure")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    paths = [args.outdir / f"gaussian_sweep_5d8d_f1.{ext}" for ext in ("png", "svg")]
    metadata_path = args.metadata_dir / "figure_source.json"
    if not args.replace and any(p.exists() for p in [*paths, metadata_path]):
        raise FileExistsError("Inspect existing outputs before using --replace.")
    grouped = load_series()
    fig, records = draw(grouped)
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        fig.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(fig)
    metadata = {
        "action": "redraw_archived_results_no_training_no_new_noise_tests",
        "source_sha256": digest(SOURCE), "source_path": str(SOURCE.resolve()),
        "script_sha256": digest(Path(__file__)), "plotted_series": records,
        "source_rows": [row for rows in grouped.values() for row in rows],
        "artifacts": [{"path": str(p.resolve()), "sha256": digest(p)} for p in paths],
        "notes": ["Only three measured noise strengths; straight lines are visual guides, not new data.",
                  "Gaussian noise: clip(image + N(0, sigma^2), 0, 1), before feature extraction.",
                  "Single-run clean-trained results; fixed clean-validation threshold per model.",
                  "Training sample counts differ: QNN 160/220, MLP 4500; test 1500.",
                  "Not noise-aware training and not a multi-seed estimate; no error bands inferred.",
                  "At sigma=0.08, 5D QNN F1 exceeds 5D MLP, but 8D QNN F1 is below 8D MLP.",
                  "MLP PR-AUC is higher than its corresponding QNN at all three Gaussian levels."],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(metadata_path)
    for record in records:
        print(f"{record['feature_dim']} {record['method']}: {record['f1']}")
    print("Verified 12 source rows, frozen thresholds, exact plotted values and annotation bounds.")


if __name__ == "__main__":
    main()
