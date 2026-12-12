"""Combine phase QPP plots and draft Figure 7 as a four-panel vector figure.

Phase results come from archived JSON; Schmidt values are parsed from the
manuscript's noise table, not the recent reconstructed-model experiments.
No training, raster-image manipulation, or cross-run baseline substitution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from draw_phase_qpp_noise_figure7 import ROOT, CASES, COLORS, digest, load_rows

STEM = "qpp_combined_noise_robustness_and_adaptation"


def load_schmidt_rows(draft):
    source = draft.read_text(encoding="utf-8")
    marker = r"\label{tab:noise}"
    if source.count(marker) != 1:
        raise ValueError("Expected exactly one manuscript noise table")
    table = source.split(marker, 1)[1].split(r"\end{table}", 1)[0]
    parsed = []
    for line in table.splitlines():
        if "&" not in line:
            continue
        fields = [part.strip().rstrip("\\").strip() for part in line.split("&")]
        if len(fields) != 3:
            continue
        try:
            f1, ap = float(fields[1]), float(fields[2])
        except ValueError:
            continue
        if not 0 <= f1 <= 1 or not 0 <= ap <= 1:
            raise ValueError("Manuscript metric outside [0,1]")
        parsed.append({"source_label": fields[0], "f1": f1, "pr_auc": ap})
    expected = ("干净测试", "Gaussian", "Gaussian", "Blur", "椒盐", "椒盐")
    if len(parsed) != len(expected):
        raise ValueError("Expected six rows in the manuscript noise table")
    for row, prefix in zip(parsed, expected):
        assert row["source_label"].startswith(prefix)
    for row, strength in zip(parsed[1:], ("0.04", "0.08", "0.9", "0.03", "0.03")):
        assert strength in row["source_label"]
    assert "干净训练" in parsed[4]["source_label"]
    assert "噪声感知训练" in parsed[5]["source_label"]
    response = [{"case": case, **row} for case, row in zip(CASES, parsed[:5])]
    recovery = [{"setting": setting, **row} for setting, row in zip(("clean train", "noise-aware train"), parsed[4:])]
    return response, recovery


def noise_panel(ax, rows):
    x = np.arange(len(rows))
    ax.plot(x, [r["f1"] for r in rows], "o-", color=COLORS["red"], lw=2.2, ms=6, label="F1")
    ax.plot(x, [r["pr_auc"] for r in rows], "s--", color=COLORS["blue"], lw=2., ms=5.5, label="PR-AUC")
    ax.set_xticks(x, ["Clean", "Gaussian\n0.04", "Gaussian\n0.08", "Blur\n0.9", "S&P\n0.03"])
    ax.set_xlim(-.20, 4.20)
    ax.legend(frameon=False, loc="lower left", fontsize=10)


def recovery_panel(ax, rows):
    x, width = np.arange(2), .32
    bars_f1 = ax.bar(x-width/2, [r["f1"] for r in rows], width, color=COLORS["orange"], label="F1", zorder=3)
    bars_ap = ax.bar(x+width/2, [r["pr_auc"] for r in rows], width, color=COLORS["green"], label="PR-AUC", zorder=3)
    for bars in (bars_f1, bars_ap):
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_xticks(x, ["Clean training", "Noise-aware training"])
    ax.set_xlim(-.58, 1.58)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    gains = {k: 100*(rows[1][k]-rows[0][k]) for k in ("f1", "pr_auc")}
    ax.text(.98, .98, f"F1: +{gains['f1']:.2f} pp\nPR-AUC: +{gains['pr_auc']:.2f} pp",
            ha="right", va="top", transform=ax.transAxes, fontsize=9.5, color="#3e4c59")


def draw(phase, phase_recovery, schmidt, schmidt_recovery):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.labelsize": 11, "axes.linewidth": .9,
        "svg.fonttype": "path", "svg.hashsalt": "qpp-combined-noise-figure7",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.6))
    fig.subplots_adjust(left=.065, right=.985, bottom=.165, top=.845, wspace=.24, hspace=.44)
    fig.suptitle("Noise robustness and noise-aware recovery", fontsize=17, y=.977)
    fig.text(.5, .94, "Phase QPP-QNN and Schmidt-QPP | archived and manuscript-reported results",
             ha="center", fontsize=10.5, color="#56616d")
    fig.text(.270, .89, "Clean-trained noise response", ha="center", fontsize=12, weight="bold", color="#3e4c59")
    fig.text(.780, .89, r"Recovery at salt-and-pepper $p=0.03$", ha="center", fontsize=12, weight="bold", color="#3e4c59")
    noise_panel(axes[0, 0], phase)
    recovery_panel(axes[0, 1], phase_recovery)
    noise_panel(axes[1, 0], schmidt)
    recovery_panel(axes[1, 1], schmidt_recovery)
    for ax, title in zip(axes.flat, (
        "(a) Phase QPP-QNN", "(b) Phase QPP-QNN",
        "(c) Schmidt-QPP — draft Figure 7", "(d) Schmidt-QPP — draft Figure 7",
    )):
        ax.set_title(title, pad=10)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.arange(0., 1.01, .2))
        ax.set_ylabel("Score")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.19, linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=4)
    notes = (
        "Sources: phase QPP-QNN archived JSON; Schmidt-QPP draft Figure 7/table. Not a matched cross-model comparison.",
        "Phase panels (a) and (b) use separate runs; (b) changes training entries from 4,500 to 22,500 and validation data.",
        "Schmidt values are manuscript-reported, not the recent reconstructed-model results. No new training. pp = percentage points.",
    )
    for y, note in zip((.093, .064, .035), notes):
        fig.text(.065, y, note, fontsize=8.5, color="#56616d")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-tex", type=Path, default=Path("D:/科研/edge_psqr_quantum_edge/main_zh.tex"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "outputs/qpp_combined_noise_figure7")
    parser.add_argument("--replace", action="store_true", help="Replace only this script's named derived artifacts")
    args = parser.parse_args()
    paths = [args.output_dir / f"{STEM}.{ext}" for ext in ("png", "svg")]
    provenance_path = args.metadata_dir / "figure_source.json"
    if not args.replace and any(p.exists() for p in [*paths, provenance_path]):
        raise FileExistsError("Derived artifacts exist; choose new output directories or --replace")
    phase, phase_recovery, phase_sources = load_rows()
    schmidt, schmidt_recovery = load_schmidt_rows(args.draft_tex)
    fig = draw(phase, phase_recovery, schmidt, schmidt_recovery)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        fig.savefig(path, dpi=300, facecolor="white")
        print(path.resolve())
    plt.close(fig)
    sources = (*phase_sources, args.draft_tex, Path(__file__), ROOT / "scripts/draw_phase_qpp_noise_figure7.py")
    provenance = {
        "action": "four_panel_redraw_from_existing_numeric_sources_no_training",
        "source_sha256": {str(p.resolve()): digest(p) for p in sources},
        "panel_a_phase_noise": phase,
        "panel_b_phase_recovery": phase_recovery,
        "panel_c_schmidt_draft_noise": schmidt,
        "panel_d_schmidt_draft_recovery": schmidt_recovery,
        "schmidt_source_kind": "rounded manuscript table tab:noise values corresponding to Figure 7; not reproduced raw metrics",
        "gains_percentage_points": {
            name: {k: 100*(rows[1][k]-rows[0][k]) for k in ("f1", "pr_auc")}
            for name, rows in (("phase", phase_recovery), ("schmidt_draft", schmidt_recovery))
        },
        "caption_zh": "相位 QPP-QNN 与 Schmidt-QPP 的噪声响应和噪声感知训练恢复。上排为相位 QPP-QNN 的已有实验记录，下排为初稿 Figure 7 对应的 Schmidt-QPP 表格数值。左列为干净训练模型在不同扰动下的 F1 和 PR-AUC，右列为椒盐 p=0.03 下的训练前后对照。纵轴均从 0 开始。相位两面板来自不同训练运行，且右上图训练条目由 4500 增至 22500，并改变验证分布。下排不是近期重建模型的复现实验；跨模型不构成严格匹配对照。",
        "uncertainty": "No uncertainty estimates added; inputs do not provide a matched multi-seed comparison",
        "artifacts_sha256": {str(p.resolve()): digest(p) for p in paths},
    }
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(provenance_path.resolve())


if __name__ == "__main__":
    main()
