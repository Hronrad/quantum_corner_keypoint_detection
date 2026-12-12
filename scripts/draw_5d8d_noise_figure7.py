"""Redraw the five archived clean-trained 5D/8D noise cases, without training.

Use the numeric JSON, not the older prose report's different MLP values.
Export a full F1/AP comparison and an explicitly labeled F1-only PPT view.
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
SOURCE = ROOT/"outputs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison.json"
SWEEP = SOURCE.with_name("saltpepper_sweep_5d8d.json")
CASES = ("clean", "gaussian_0.04", "gaussian_0.08", "blur_0.9", "saltpepper_0.03")
TICKS = ("Clean", "Gaussian\n0.04", "Gaussian\n0.08", "Blur\n0.9", "S&P\n0.03")
SERIES = (("5D", "QNN"), ("5D", "MLP"), ("8D", "QNN"), ("8D", "MLP"))
COLORS = {("5D","QNN"): "#7054BD", ("5D","MLP"): "#41749E",
          ("8D","QNN"): "#168777", ("8D","MLP"): "#CE802A"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows():
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = [r for r in payload if r["feature_dim"] in ("5D", "8D") and r["method"] in ("QNN", "MLP")]
    assert len(rows) == 20
    grouped = {}
    for dim, model in SERIES:
        group = []
        for case in CASES:
            matches = [r for r in rows if (r["feature_dim"],r["method"],r["case"]) == (dim,model,case)]
            assert len(matches) == 1
            row = matches[0]
            assert row["test_samples"] == 1500
            assert row["train_samples"] == (4500 if model == "MLP" else {"5D":160,"8D":220}[dim])
            for key in ("precision", "recall", "f1", "pr_auc", "threshold"):
                assert np.isfinite(row[key]) and 0 <= row[key] <= 1
            np.testing.assert_allclose(row["f1"], 2*row["precision"]*row["recall"]/(row["precision"]+row["recall"]), atol=1e-12, rtol=0)
            group.append(row)
        assert len({r["threshold"] for r in group}) == 1
        grouped[dim,model] = group
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
    for dim, model in SERIES:
        for case, p in (("clean",0.),("saltpepper_0.03",.03)):
            a = next(r for r in grouped[dim,model] if r["case"] == case)
            b = next(r for r in sweep if (r["feature_dim"],r["method"],r["saltpepper_value"]) == (dim,model,p))
            for key in ("f1","pr_auc","precision","recall","threshold","train_samples","test_samples"):
                assert a[key] == b[key], f"Archives disagree: {dim}/{model}/{case}/{key}"
    for dim in ("5D","8D"):
        assert all(q["pr_auc"] < m["pr_auc"] for q,m in zip(grouped[dim,"QNN"],grouped[dim,"MLP"]))
    return rows, grouped


def curve(ax, grouped, key, metric, records):
    dim, model = key
    y = np.array([r[metric] for r in grouped[key]])
    is_qnn = model == "QNN"
    line, = ax.plot(np.arange(5), y, color=COLORS[key], lw=2.5,
                    linestyle="-" if is_qnn else "--", marker="D" if is_qnn else "o",
                    ms=6, markeredgewidth=1.4, markerfacecolor=COLORS[key] if is_qnn else "white",
                    label=f"{dim} {model}")
    np.testing.assert_array_equal(line.get_ydata(), [r[metric] for r in grouped[key]])
    records.append({"dimension":dim,"model":model,"metric":metric,"cases":list(CASES),"values":y.tolist()})
    return y


def draw(grouped, f1_only):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11.5,"axes.titlesize":15,
                         "axes.labelsize":12,"svg.fonttype":"path","svg.hashsalt":"5d8d-five-noise-cases"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
    fig.subplots_adjust(left=.057,right=.985,top=.78,bottom=.30,wspace=.21)
    fig.suptitle("5D/8D QNN versus MLP: clean-trained noise robustness",fontsize=19,y=.972)
    fig.text(.5,.908,"Archived single-run results; clean-validation thresholds held fixed across all five conditions.",
             ha="center",fontsize=11.3,color="#566171")
    records = []
    for index, ax in enumerate(axes):
        if f1_only:
            dim = ("5D","8D")[index]
            qnn = np.array([r["f1"] for r in grouped[dim,"QNN"]])
            mlp = np.array([r["f1"] for r in grouped[dim,"MLP"]])
            for model in ("QNN","MLP"):
                key = dim, model
                y = curve(ax, grouped, key, "f1", records)
                for i, value in enumerate(y):
                    above = qnn[i] >= mlp[i] if model == "QNN" else mlp[i] >= qnn[i]
                    ax.annotate(f"{value:.3f}", (i,value), xytext=(0,8 if above else -10),
                                textcoords="offset points", ha="center", va="bottom" if above else "top",
                                fontsize=9.6,color=COLORS[key])
            gains = [(TICKS[i].replace("\n"," "),100*(qnn[i]-mlp[i])) for i in range(5) if qnn[i]>mlp[i]]
            note = "Observed QNN F1 lead\n" + "\n".join(f"{case}: +{gain:.2f} pp" for case,gain in gains)
            ax.text(.04,.10,note,transform=ax.transAxes,va="bottom",fontsize=10.6,color=COLORS[dim,"QNN"],
                    linespacing=1.6,bbox={"facecolor":"white","edgecolor":"#E1E5EB","boxstyle":"round,pad=.6"})
            ax.set_title(f"({chr(97+index)}) {dim}: fixed-threshold F1",pad=13)
            ax.set_ylabel("F1")
        else:
            metric = ("f1","pr_auc")[index]
            for key in SERIES:
                curve(ax,grouped,key,metric,records)
            ax.set_title("(a) Fixed-threshold F1" if index == 0 else "(b) Threshold-independent PR-AUC",pad=13)
            ax.set_ylabel("F1" if index == 0 else "PR-AUC (average precision)")
        ax.set_xticks(np.arange(5),TICKS)
        ax.set_xlim(-.25,4.25)
        ax.set_ylim(0,1.06)
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#8E9299",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    if f1_only:
        handles, labels = [], []
        for ax in axes:
            h,l = ax.get_legend_handles_labels()
            handles += h
            labels += l
    else:
        handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="center",bbox_to_anchor=(.5,.173),ncol=4,
               frameon=False,fontsize=11.7,handlelength=2.5,columnspacing=2.6)
    fig.text(.5,.093,"Training samples: 5D QNN 160; 8D QNN 220; each MLP 4,500. Shared test set: 1,500 patches. Not sample-matched.",
             ha="center",fontsize=9.4,color="#566171")
    fig.text(.5,.055,"Source: archived feature_dim_noise_comparison.json; no retraining or seed averaging. pp = percentage points.",
             ha="center",fontsize=9.4,color="#566171")
    if f1_only:
        fig.text(.5,.017,"MLP has higher PR-AUC in all five conditions; see the companion full-metric figure.",
                 ha="center",fontsize=9.4,color="#566171")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [*fig.texts,*fig.legends,*[t for ax in axes for t in [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]]]:
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, f"Clipped annotation: {artist}"
    assert all(len(ax.lines) == (2 if f1_only else 4) and not ax.collections for ax in axes)
    return fig, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=ROOT/"docs")
    parser.add_argument("--metadata-dir",type=Path,default=ROOT/"outputs/qnn_5d8d_noise_figure7")
    parser.add_argument("--replace",action="store_true")
    args = parser.parse_args()
    stems = ("qnn_5d8d_noise_figure7","qnn_5d8d_noise_figure7_f1")
    targets = [args.outdir/f"{stem}.{ext}" for stem in stems for ext in ("png","svg")]
    metadata_path = args.metadata_dir/"figure_source.json"
    if not args.replace and any(p.exists() for p in [*targets,metadata_path]):
        raise FileExistsError("Inspect existing derived outputs before using --replace")
    rows, grouped = load_rows()
    metadata = {
        "action":"redraw_archived_results_no_training_no_new_noise_tests",
        "sources_sha256":{str(p.resolve()):digest(p) for p in (SOURCE,SWEEP,Path(__file__))},
        "source_rows":rows, "figures":{},
        "notes":["All five requested conditions are retained; categorical x-axis is not a common noise-intensity scale.",
                 "Clean-trained models with thresholds selected once on clean validation; no noise-aware training.",
                 "Single-run results; not five-seed averages and no uncertainty bands inferred.",
                 "Training samples differ: QNN 160/220 versus MLP 4500; shared held-out test set has 1500 patches.",
                 "MLP PR-AUC is higher in every case. The QNN F1 advantage applies only to specified conditions.",
                 "Use current raw JSON, not the older prose report's differing MLP values."],
        "caption_zh":"在该存档干净训练、固定干净验证阈值协议下，椒盐噪声 p=0.03 时，5D 和 8D QNN 的 F1 分别比对应 MLP 高 8.81 和 8.56 个百分点；5D QNN 在 Gaussian 0.08 下高 11.59 个百分点。训练样本量未配平，所示为单次实验结果，不代表各类噪声下的全面优势。",
    }
    args.outdir.mkdir(parents=True,exist_ok=True)
    args.metadata_dir.mkdir(parents=True,exist_ok=True)
    for stem, f1_only in zip(stems,(False,True)):
        fig, records = draw(grouped,f1_only)
        artifacts = []
        for ext in ("png","svg"):
            path = args.outdir/f"{stem}.{ext}"
            fig.savefig(path,dpi=300,facecolor="white")
            artifacts.append({"path":str(path.resolve()),"sha256":digest(path)})
            print(path)
        plt.close(fig)
        metadata["figures"][stem] = {"plotted_series":records,"artifacts":artifacts}
    metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(metadata_path)
    print("Verified 20 source rows, frozen thresholds, sweep consistency, exact plot values and annotation bounds.")


if __name__ == "__main__":
    main()
