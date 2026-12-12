"""Compact the existing four-panel QPP figure into two presentation-ready panels.

Uses the saved source snapshot of the four-panel figure. Original numeric
records and model provenance are preserved; no experiments are rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEM = "qpp_noise_robustness_compact"
COLORS = {"phase": "#7054BD", "schmidt": "#168777"}
PANEL_KEYS = ("panel_a_phase_noise", "panel_b_phase_recovery", "panel_c_schmidt_draft_noise", "panel_d_schmidt_draft_recovery")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, count in zip(PANEL_KEYS, (5, 2, 5, 2)):
        assert len(payload[key]) == count, f"Unexpected row count: {key}"
        for row in payload[key]:
            assert all(np.isfinite(row[k]) and 0 <= row[k] <= 1 for k in ("f1", "pr_auc"))
    assert [r["case"] for r in payload[PANEL_KEYS[0]]] == [r["case"] for r in payload[PANEL_KEYS[2]]]
    # Ensure this redraw still refers to the same archived files/manuscript.
    for source, expected in payload["source_sha256"].items():
        if digest(source) != expected:
            raise ValueError(f"Upstream source changed; review the figure provenance first: {source}")
    return payload


def draw(payload):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.linewidth": .9, "hatch.linewidth": .85,
        "svg.fonttype": "path", "svg.hashsalt": "qpp-noise-compact",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw={"width_ratios": [1.03, 1.]})
    fig.subplots_adjust(left=.062, right=.985, bottom=.285, top=.83, wspace=.23)
    fig.suptitle("QPP noise robustness and noise-aware recovery", fontsize=17, y=.975)

    ax = axes[0]
    line_records = []
    x = np.arange(5)
    for model, label, key in (
        ("phase", "Phase QPP-QNN", PANEL_KEYS[0]),
        ("schmidt", "Schmidt-QPP*", PANEL_KEYS[2]),
    ):
        for metric, metric_label, style, marker in (
            ("f1", "F1", "-", "o"), ("pr_auc", "PR-AUC", "--", "s"),
        ):
            values = [r[metric] for r in payload[key]]
            ax.plot(x, values, color=COLORS[model], ls=style, marker=marker,
                    lw=2.15, ms=5.8, markerfacecolor=COLORS[model] if metric == "f1" else "white",
                    markeredgewidth=1.4, label=f"{label} · {metric_label}", zorder=3)
            line_records.append({"model": model, "metric": metric, "values": values})
    ax.set_xticks(x, ["Clean", "Gaussian\n0.04", "Gaussian\n0.08", "Blur\n0.9", "S&P\n0.03"])
    ax.set_xlim(-.18, 4.18)
    ax.set_title("(a) Clean-trained noise response", pad=13)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=9.1,
              handlelength=2.1, columnspacing=1.2, handletextpad=.5, borderaxespad=.4)

    ax = axes[1]
    width = .35
    bar_records = []
    for model, key, centers in (
        ("phase", PANEL_KEYS[1], (0., 1.)),
        ("schmidt", PANEL_KEYS[3], (2.55, 3.55)),
    ):
        for metric, center in zip(("f1", "pr_auc"), centers):
            for index, regime in enumerate(("clean", "noise_aware")):
                height = payload[key][index][metric]
                position = center + (-width/2 if index == 0 else width/2)
                bars = ax.bar(position, height, width,
                              facecolor="white" if index == 0 else COLORS[model],
                              edgecolor=COLORS[model], linewidth=1.3,
                              hatch="///" if index == 0 else None, zorder=3)
                ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9.5)
                bar_records.append({"model": model, "metric": metric, "regime": regime,
                                    "value": height, "x": position})
        label = "Phase QPP-QNN" if model == "phase" else "Schmidt-QPP*"
        center = np.mean(centers)
        ax.plot([centers[0]-.42, centers[1]+.42], [-.132, -.132],
                transform=ax.get_xaxis_transform(), clip_on=False, color=COLORS[model], lw=1.25)
        ax.text(center, -.17, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=11, color=COLORS[model], weight="bold")
    ax.set_xticks([0., 1., 2.55, 3.55], ["F1", "PR-AUC", "F1", "PR-AUC"])
    ax.set_xlim(-.65, 4.20)
    ax.set_title(r"(b) Noise-aware recovery at S&P $p=0.03$", pad=13)
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="#647182", hatch="///", label="Clean training"),
        Patch(facecolor="#647182", edgecolor="#647182", label="Noise-aware training"),
    ], loc="upper left", ncol=2, frameon=False, fontsize=9.5, handlelength=1.6, columnspacing=1.3)
    for ax in axes:
        ax.set_ylim(0., 1.05)
        ax.set_yticks(np.arange(0., 1.01, .2))
        ax.set_ylabel("Score")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.19, linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=4)

    notes = (
        "Sources: phase QPP-QNN archived records; Schmidt-QPP*: draft Fig. 7/table, not the recent reconstructed-model results.",
        "Phase panels use separate runs; noise-aware training changes entries from 4,500 to 22,500 and the validation data.",
        "Reported point estimates; no new training or matched cross-model comparison.",
    )
    for y, note in zip((.115, .077, .039), notes):
        fig.text(.062, y, note, fontsize=8.5, color="#56616d")
    return fig, line_records, bar_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, default=ROOT / "outputs/qpp_combined_noise_figure7/figure_source.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "outputs/qpp_noise_compact")
    parser.add_argument("--replace", action="store_true", help="Replace only this script's named derived artifacts")
    args = parser.parse_args()
    targets = [args.output_dir / f"{STEM}.{ext}" for ext in ("png", "svg")]
    metadata_path = args.metadata_dir / "figure_source.json"
    if not args.replace and any(p.exists() for p in [*targets, metadata_path]):
        raise FileExistsError("Derived artifacts exist; choose new output directories or --replace")
    payload = load_data(args.source_json)
    fig, lines, bars = draw(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        fig.savefig(target, dpi=300, facecolor="white")
        print(target.resolve())
    plt.close(fig)
    metadata = {
        "action": "two_panel_redraw_of_existing_four_panel_figure_no_training",
        "source_snapshot": str(args.source_json.resolve()),
        "source_sha256": {**payload["source_sha256"], str(args.source_json.resolve()): digest(args.source_json), str(Path(__file__).resolve()): digest(__file__)},
        "line_series": lines, "bars": bars,
        "original_data": {key: payload[key] for key in PANEL_KEYS},
        "schmidt_source_kind": payload["schmidt_source_kind"],
        "caption_zh": "相位 QPP-QNN 与 Schmidt-QPP 的噪声响应和噪声感知训练恢复。左图叠加两种模型的 F1（实线圆点）和 PR-AUC（虚线方块）；右图在椒盐 p=0.03 下，按模型及指标分组展示干净训练（斜纹柱）和噪声感知训练（实心柱）。紫色为相位 QPP-QNN，绿色为 Schmidt-QPP。相位数据来自项目历史记录，Schmidt 数值来自初稿 Figure 7 对应表格，不是近期重建模型结果。相位左右面板来自不同训练运行，右图增广条目由 4500 增至 22500，并改变验证分布。跨模型不构成严格匹配对照。",
        "uncertainty": payload["uncertainty"],
        "artifacts_sha256": {str(p.resolve()): digest(p) for p in targets},
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metadata_path.resolve())


if __name__ == "__main__":
    main()
