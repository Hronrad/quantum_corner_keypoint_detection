"""Draw a Figure-7-style phase QPP-QNN comparison from archived JSON results.

This script does not train or combine checkpoints. Panels are separate archived
runs; their distinct clean-trained salt-and-pepper baselines remain unchanged.
Exports a PNG and an SVG to docs, plus machine-readable source provenance.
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
STEM = "phase_qpp_noise_robustness_and_adaptation"
CASES = ("clean", "gaussian_0.04", "gaussian_0.08", "blur_0.9", "saltpepper_0.03")
SETTINGS = ("clean_train_saltpepper_test", "noise_aware_train_saltpepper_test")
COLORS = {"red": "#C94C45", "blue": "#3569A8", "orange": "#E07A2D", "green": "#3A8D6D"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows():
    noise_path = ROOT / "outputs/qpp/noise/qpp_noise_robustness_results.json"
    aware_path = ROOT / "outputs/qpp/noise_aware/qpp_noise_aware_results.json"
    noise = json.loads(noise_path.read_text(encoding="utf-8"))
    aware = json.loads(aware_path.read_text(encoding="utf-8"))
    noise = [row for row in noise if row.get("model") == "qpp_qnn2"]
    rows = []
    for case in CASES:
        matches = [row for row in noise if row["case"] == case]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one phase-QPP noise row for {case}")
        rows.append(matches[0])
    recovery = []
    for setting in SETTINGS:
        matches = [row for row in aware if row["name"] == setting]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one recovery row for {setting}")
        recovery.append(matches[0])
    for row in rows + recovery:
        assert row["n_qubits"] == 2 and row["layers"] == 2
        assert row["feature_set"] == "lambda12" and row["test_samples"] == 1500
        assert all(np.isfinite(row[k]) and 0 <= row[k] <= 1 for k in ("f1", "pr_auc", "precision", "recall"))
        expected_f1 = 2 * row["precision"] * row["recall"] / (row["precision"] + row["recall"])
        assert abs(expected_f1 - row["f1"]) < 1e-10
    assert len({row["threshold"] for row in rows}) == 1
    assert [row["train_samples"] for row in recovery] == [4500, 22500]
    return rows, recovery, (noise_path, aware_path)


def draw(rows, recovery):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.linewidth": .9, "svg.fonttype": "path",
        "svg.hashsalt": "phase-qpp-noise-figure7",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=.063, right=.985, bottom=.235, top=.795, wspace=.23)
    fig.suptitle("Phase QPP-QNN: noise robustness and noise-aware recovery", fontsize=16, y=.973)
    fig.text(.5, .916, "2 qubits  |  2 variational layers  |  ordered eigenvalue inputs", ha="center", fontsize=10, color="#56616d")

    x = np.arange(len(rows))
    axes[0].plot(x, [r["f1"] for r in rows], "o-", color=COLORS["red"], lw=2.2, ms=6, label="F1")
    axes[0].plot(x, [r["pr_auc"] for r in rows], "s--", color=COLORS["blue"], lw=2.0, ms=5.5, label="PR-AUC")
    axes[0].set_xticks(x, ["Clean", "Gaussian\n0.04", "Gaussian\n0.08", "Blur\n0.9", "S&P\n0.03"])
    axes[0].set_xlim(-.20, 4.20)
    axes[0].set_title("(a) Clean-trained phase QPP-QNN", pad=12)
    axes[0].legend(frameon=False, loc="lower left", fontsize=10)

    x2, width = np.arange(2), .32
    bars_f1 = axes[1].bar(x2 - width/2, [r["f1"] for r in recovery], width, color=COLORS["orange"], label="F1", zorder=3)
    bars_pr = axes[1].bar(x2 + width/2, [r["pr_auc"] for r in recovery], width, color=COLORS["green"], label="PR-AUC", zorder=3)
    axes[1].bar_label(bars_f1, fmt="%.3f", padding=4, fontsize=10)
    axes[1].bar_label(bars_pr, fmt="%.3f", padding=4, fontsize=10)
    axes[1].set_xticks(x2, ["Clean training", "Noise-aware training"])
    axes[1].set_xlim(-.58, 1.58)
    axes[1].set_title(r"(b) Salt-and-pepper $p=0.03$", pad=12)
    axes[1].legend(frameon=False, loc="upper left", fontsize=10)
    f1_gain = 100 * (recovery[1]["f1"] - recovery[0]["f1"])
    ap_gain = 100 * (recovery[1]["pr_auc"] - recovery[0]["pr_auc"])
    axes[1].text(.98, .98, f"F1: +{f1_gain:.2f} pp\nPR-AUC: +{ap_gain:.2f} pp", ha="right", va="top", transform=axes[1].transAxes, fontsize=9.5, color="#3e4c59")
    for axis in axes:
        axis.set_ylim(0., 1.05)
        axis.set_yticks(np.arange(0., 1.01, .2))
        axis.set_ylabel("Score")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.19, linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="both", length=4)

    fig.text(.063, .107, "Panels (a) and (b) are separate archived runs with different clean baselines; these are single-run results.", fontsize=8.6, color="#56616d")
    fig.text(.063, .064, "Panel (b): 4,500 clean training entries vs 22,500 augmented entries; validation data also changes. pp = percentage points.", fontsize=8.6, color="#56616d")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "outputs/phase_qpp_noise_figure7")
    parser.add_argument("--replace", action="store_true", help="Replace only this script's named derived artifacts")
    args = parser.parse_args()
    targets = [args.output_dir / f"{STEM}.{ext}" for ext in ("png", "svg")]
    provenance_path = args.metadata_dir / "figure_source.json"
    if not args.replace and any(p.exists() for p in [*targets, provenance_path]):
        raise FileExistsError("Derived artifacts exist; use another output directory or --replace")
    rows, recovery, sources = load_rows()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    fig = draw(rows, recovery)
    for path in targets:
        fig.savefig(path, dpi=300, facecolor="white")
        print(path.resolve())
    plt.close(fig)
    provenance = {
        "action": "redraw_existing_results_no_training",
        "model": "Phase-coordinate QPP-QNN, 2q L2, lambda12",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (*sources, Path(__file__))},
        "panel_a": rows, "panel_b": recovery,
        "panel_b_gains_percentage_points": {k: 100*(recovery[1][k]-recovery[0][k]) for k in ("f1", "pr_auc")},
        "notes": [
            "Separate archived training runs in the two panels; do not pair panel (a)'s S&P baseline with panel (b)'s adapted model.",
            "Single stored run per setting, not a multi-seed estimate; no uncertainty bars are inferred.",
            "Panel (b) changes training entries (4500 to 22500) and validation distribution; training-update budgets are not matched by this comparison.",
            "Both y axes start at zero. PR-AUC values are plotted as recorded in the original result files.",
        ],
        "caption_zh": "相位坐标 QPP-QNN 的噪声鲁棒性与噪声感知恢复。左图：干净训练模型在固定干净验证阈值下的不同扰动响应。右图：椒盐 p=0.03 下，干净训练与混合噪声增广训练的 F1 和 PR-AUC。两面板来自不同训练运行，右图训练条目由 4500 增至 22500，并改变验证数据分布；所示数值不是多种子均值。",
        "artifacts_sha256": {str(p.resolve()): digest(p) for p in targets},
    }
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(provenance_path.resolve())


if __name__ == "__main__":
    main()
