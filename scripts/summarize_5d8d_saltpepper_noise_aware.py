"""Create reference-style charts and a Chinese repository experiment report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_5d8d_saltpepper_noise_aware import ROOT, MODELS, REGIMES, sha256, write_json, mean_sd

QNN_COLOR, MLP_COLOR = "#7054BD", "#168777"
LABELS = {"5d_qnn": "5D QNN", "5d_mlp": "5D MLP", "8d_qnn": "8D QNN", "8d_mlp": "8D MLP"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(summary, model, regime, policy=None):
    return sorted([r for r in summary if r["model"] == model and r["regime"] == regime
                   and (r["main"] if policy is None else r["threshold_policy"] == policy)], key=lambda r: r["p"])


def at(summary, model, regime, p, policy=None):
    return next(r for r in selected(summary, model, regime, policy) if r["p"] == p)


def plot(summary, protocol, dimension=None):
    """A dimension-specific before/after plot, or all four aware models."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.titlesize": 16, "axes.labelsize": 12,
                         "svg.fonttype": "path", "svg.hashsalt": "5d8d-aware-2026"})
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6))
    fig.subplots_adjust(left=.055, right=.98, top=.76, bottom=.30, wspace=.23)
    if dimension is not None:
        title = f"{dimension}D: salt-and-pepper robustness before and after noise-aware training"
        series = [(f"{dimension}d_{kind}", regime) for kind in ("qnn", "mlp") for regime in REGIMES]
    else:
        title = "5D/8D QNN versus MLP after noise-aware training"
        series = [(model, "noise_aware") for model in MODELS]
    fig.suptitle(title, fontsize=20, y=.976)
    fig.text(.5, .911, f"Mean ± training-seed SD ({len(protocol['training_seeds'])} seeds), after averaging noise repeats; frozen thresholds.",
             ha="center", fontsize=12.7, color="#566171")
    records = []
    for ax, metric in zip(axes, ("f1", "pr_auc")):
        ax.axvspan(max(protocol["train_probabilities"]), max(protocol["test_probabilities"])+.004,
                   color="#E7E9EC", alpha=.40, zorder=0)
        ax.axvline(max(protocol["train_probabilities"]), color="#9BA4B1", linestyle=":", lw=1.25)
        for model, regime in series:
            group = selected(summary, model, regime)
            x = np.array([r["p"] for r in group])
            y = np.array([r[metric+"_mean"] for r in group])
            sd = np.array([r[metric+"_std"] for r in group])
            if dimension is not None:
                color = QNN_COLOR if model.endswith("qnn") else MLP_COLOR
                solid = regime == "noise_aware"
                suffix = "noise-aware" if solid else "clean-trained"
                label = f"{LABELS[model]} ({protocol['models'][model]['parameters']}p) · {suffix}"
            else:
                color = QNN_COLOR if model.startswith("5d") else MLP_COLOR
                solid = model.endswith("qnn")
                label = f"{LABELS[model]} ({protocol['models'][model]['parameters']}p) · noise-aware"
            line, = ax.plot(x, y, color=color, lw=2.6, linestyle="-" if solid else "--",
                            marker="D" if solid else "o", ms=5.5, markeredgewidth=1.5,
                            markerfacecolor=color if solid else "white", label=label)
            ax.fill_between(x, np.maximum(0, y-sd), np.minimum(1, y+sd), color=color, alpha=.12)
            np.testing.assert_array_equal(line.get_ydata(), y)
            records.append({"model": model, "regime": regime, "metric": metric,
                            "p": x.tolist(), "mean": y.tolist(), "sd": sd.tolist()})
        ax.set_xlim(-.004, .204)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.arange(0, .201, .025))
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.set_xlabel(r"Salt-and-pepper corruption probability $p$ (total salt + pepper)", labelpad=7)
        ax.set_ylabel("F1" if metric == "f1" else "PR-AUC (average precision)")
        ax.set_title("Fixed-threshold F1" if metric == "f1" else "Threshold-independent PR-AUC", pad=13)
        ax.grid(color="#8E9299", alpha=.17)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="center", bbox_to_anchor=(.5, .164),
               fontsize=11.7, handlelength=2.4, columnspacing=2.6)
    fig.text(.5, .078, f"All models: {protocol['splits']['train']['samples']:,} training samples, {protocol['epochs']} epochs, same noise views and update counts; parameters are not matched.",
             ha="center", fontsize=10.1, color="#566171")
    validation = "Clean-trained: clean validation; noise-aware: mixed validation." if dimension else "All shown models use mixed validation."
    fig.text(.5, .040, "Shaded x-region: beyond training noise range. " + validation,
             ha="center", fontsize=10.1, color="#566171")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [*fig.texts, *fig.legends]
    for ax in axes:
        artists += [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    for artist in artists:
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, f"Clipped: {artist}"
    return fig, records


def cell(row, metric):
    return f"{row[metric+'_mean']:.4f} ± {row[metric+'_std']:.4f}"


def report(protocol, results, audit, run_dir):
    summary, raw = results["summary"], results["raw"]
    n_seeds = len(protocol["training_seeds"])
    train, val, test = (protocol["splits"][s] for s in ("train", "val", "test"))
    pos_weight = (train["samples"]-train["positive_samples"])/train["positive_samples"]
    lines = [
        "# 5D 和 8D QNN 与 MLP 的椒盐噪声感知训练对比", "",
        "本实验补齐 5D、8D QNN 以及同特征经典 MLP 的噪声感知训练，并重新运行各模型的干净训练基线。"
        "以下结果来自新的等训练样本量实验，不是把旧单次扫描曲线与新模型拼接。", "",
        "## 核心结果", "",
    ]
    for dim in (5, 8):
        qnn, mlp = f"{dim}d_qnn", f"{dim}d_mlp"
        for p in (.05, .10):
            q0, q1 = at(summary,qnn,"clean",p), at(summary,qnn,"noise_aware",p)
            m0, m1 = at(summary,mlp,"clean",p), at(summary,mlp,"noise_aware",p)
            lines.append(f"- {dim}D，p={p:.2f}：QNN 的 F1 {q0['f1_mean']:.4f} → {q1['f1_mean']:.4f}，"
                         f"PR-AUC {q0['pr_auc_mean']:.4f} → {q1['pr_auc_mean']:.4f}；"
                         f"MLP 的 F1 {m0['f1_mean']:.4f} → {m1['f1_mean']:.4f}，"
                         f"PR-AUC {m0['pr_auc_mean']:.4f} → {m1['pr_auc_mean']:.4f}。")
    lines += ["", "### 同样进行噪声感知训练后 谁更好", "",
              "| 维度 | p | QNN F1 | MLP F1 | QNN PR-AUC | MLP PR-AUC |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for dim in (5, 8):
        for p in (0., .03, .05, .10, .20):
            q, m = (at(summary,f"{dim}d_{kind}","noise_aware",p) for kind in ("qnn","mlp"))
            lines.append(f"| {dim}D | {p:.3f} | {cell(q,'f1')} | {cell(m,'f1')} | {cell(q,'pr_auc')} | {cell(m,'pr_auc')} |")
    lines += ["", "这里的 ± 是训练种子间的样本标准差，不是置信区间。"
              "下列胜出计数只描述预设离散测试点的均值，不代表统计显著性或对连续噪声区间的证明。", ""]
    for dim in (5, 8):
        qrows = selected(summary,f"{dim}d_qnn","noise_aware")
        mrows = selected(summary,f"{dim}d_mlp","noise_aware")
        counts = {metric: sum(q[metric+"_mean"] > m[metric+"_mean"] for q,m in zip(qrows,mrows)) for metric in ("f1","pr_auc")}
        lines.append(f"- {dim}D：QNN 在 {len(qrows)} 个预设测试点中，F1 均值高于 MLP 的点数为 {counts['f1']}，PR-AUC 为 {counts['pr_auc']}。")
    lines += ["", "应把“某模型在噪声感知训练后改善”与“它优于同样经过噪声感知训练的 MLP”分开判断。"
              "干净数据表现、加噪后的绝对分数以及 PR-AUC 都需保留；不能只用相对保留率或挑选单个有利噪声点概括量子优势。", "",
              "## 实验设置", "",
              "| 模型 | 输入特征维数 | 结构 | 可训练参数数 |", "| --- | ---: | --- | ---: |",
              "| 5D QNN | 5 | 5 比特，3 层重上传，CNOT 环，全部 Z 读出 | 51 |",
              "| 5D MLP | 5 | 5–32–16–1，ReLU | 737 |",
              "| 8D QNN | 8 | 8 比特，2 层重上传，可训练输入缩放，Z 与相邻 ZZ 读出 | 81 |",
              "| 8D MLP | 8 | 8–48–24–1，ReLU | 1633 |", "",
              "5D 特征为 [Ix, Iy, λ₁, λ₂, R]；8D 为 [Ix, Iy, Ix², Iy², IxIy, λ₁, λ₂, R]。"
              "两种维度从同一组原始图像、中心坐标和标签导出，5D 是 8D 对应列的精确选择。", "",
              f"数据源：`{protocol['data_path']}`。", "",
              f"- 固定图像级划分：训练 {train['images']} 张图像／{train['samples']:,} 个 patch；验证 {val['images']}／{val['samples']:,}；测试 {test['images']}／{test['samples']:,}。正类比例依次为 {train['positive_fraction']:.1%}、{val['positive_fraction']:.1%}、{test['positive_fraction']:.1%}，patch 大小为 9×9。",
              f"- 每个模型和训练方式均使用全部 {train['samples']:,} 个训练样本；{protocol['epochs']} epochs，batch size {protocol['batch_size']}，Adam 学习率 {protocol['learning_rate']}，{audit['equal_optimizer_steps']:,} 次更新；带正类权重 {pos_weight:g} 的 BCE。没有针对测试结果调参。",
              f"- 训练种子：{protocol['training_seeds']}；测试噪声种子：{protocol['noise_seeds']}。每个训练种子内，干净／噪声感知版本从相同参数开始，所有模型使用相同 minibatch 顺序和图像级增广安排。",
              "- 噪声施加到完整原图，再取 patch 和重新提取特征；每个像素以 p/2 置零、p/2 置一。各模型共享加噪图像，各强度的掩码嵌套；训练、验证、测试使用独立随机命名空间。",
              f"- 训练噪声概率：{protocol['train_probabilities']}；每个强度缓存 {protocol['train_noise_views']} 组噪声图像。每轮每张图像有 50% 概率保持干净，否则均匀选择训练强度与噪声视图；每个原 patch 每轮只出现一次，不增加更新次数。",
              f"- 测试概率：{protocol['test_probabilities']}；p>0 每点 {len(protocol['noise_seeds'])} 组噪声重复，p=0 只评估一次；p>0.10 属于训练噪声范围外的测试。",
              "- 归一化仅拟合干净训练集并冻结。QNN 对 z-score 截断至 [-3,3] 后乘 π/3；MLP 使用不截断的 z-score。两者保留各自常用预处理，因此是同原始特征的端到端模型比较，并非只改变线路的完全等输入映射实验。",
              f"- 干净训练按干净验证 AP 选 checkpoint；噪声感知训练按 50% 干净与 50% 均匀加噪验证集的 AP 选择；每 {protocol['eval_every']} epochs 评估一次，AP 相同时选验证 BCE 更小者。全部模型选择完成后才开始测试推理。",
              "- 主图阈值分别在干净／混合验证集上最大化 F1，遇到并列选更低阈值，随后在整条测试曲线上冻结。主图的提升包含训练、checkpoint 选择与阈值适应，不能全归因于权重学习。",
              f"- PR-AUC 使用非插值 average precision，按相同分数分组计算，不是梯形面积。先在每个训练种子内平均噪声重复，再计算 {n_seeds} 个训练种子的均值与样本标准差。", "",
              "### 与旧 5D 和 8D 实验的区别", "",
              f"旧扫描的 QNN 训练样本数为 160／220，MLP 为 4,500；本次统一为 {train['samples']:,}，并重新训练全部干净基线。"
              "QNN 使用与旧线路等价的 PyTorch 批量精确态矢模拟；MLP 保留旧隐藏层宽度，但改用 PyTorch 和统一的优化预算、损失、验证流程，不是原 sklearn checkpoint 的继续训练。"
              "因此不能期待本次干净曲线与旧图逐点一致，也不能用这次结果替换旧实验的数值而不更新实验协议。", "",
              "模型参数数未配平，超参数也未对每种架构单独搜索；等样本量与等更新次数不等于等模型容量或各模型都达到最优性能。"
              "5D 与 8D 同时改变了特征、比特数、层数、读出和输入缩放，因此二者差异不能单独归因于特征维数。"
              "实验是单一合成数据划分上的理想态矢模拟，误差带不包含数据集重采样、量子测量 shot 噪声或硬件噪声。", "",
              "## 噪声感知训练的配对增益", "",
              "同一种子内先求噪声重复均值，再计算噪声感知减干净训练。正增益种子数只描述方向一致性。", "",
              "| 模型 | p | ΔF1 均值 ± SD | F1 正增益种子数 | ΔPR-AUC 均值 ± SD | PR-AUC 正增益种子数 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for gain in results["paired_gains"]:
        if gain["p"] in (.05,.10):
            lines.append(f"| {LABELS[gain['model']]} | {gain['p']:.2f} | {gain['f1_gain_mean']:+.4f} ± {gain['f1_gain_std']:.4f} | "
                         f"{gain['f1_positive_seed_pairs']}/{n_seeds} | {gain['pr_auc_gain_mean']:+.4f} ± {gain['pr_auc_gain_std']:.4f} | {gain['pr_auc_positive_seed_pairs']}/{n_seeds} |")
    lines += ["", "## 阈值选择策略对照", "",
              "下面让噪声感知 checkpoint 也在干净验证集上选一次阈值，再固定于所有测试噪声。"
              "这一对照消除阈值校准集不同的影响，但 checkpoint 本身仍按各自训练方式的验证分布选择，不是完全隔离所有适应环节的消融。", "",
              "| 模型 | p | 干净训练 干净验证阈值 F1 | 噪声感知 干净验证阈值 F1 | 噪声感知 混合验证阈值 F1 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        for p in (.05,.10):
            a = at(summary,model,"clean",p,"clean_val")
            b = at(summary,model,"noise_aware",p,"clean_val")
            c = at(summary,model,"noise_aware",p,"mixed_val")
            lines.append(f"| {LABELS[model]} | {p:.2f} | {cell(a,'f1')} | {cell(b,'f1')} | {cell(c,'f1')} |")
    lines += ["", "## 全部曲线数值", ""]
    for dim in (5,8):
        for metric, label in (("f1","F1"),("pr_auc","PR-AUC")):
            lines += [f"### {dim}D {label}", "", "| p | QNN 干净训练 | QNN 噪声感知 | MLP 干净训练 | MLP 噪声感知 |",
                      "| ---: | ---: | ---: | ---: | ---: |"]
            for p in protocol["test_probabilities"]:
                values = [cell(at(summary,f"{dim}d_{kind}",regime,p),metric) for kind in ("qnn","mlp") for regime in REGIMES]
                lines.append("| "+f"{p:.3f} | "+" | ".join(values)+" |")
            lines.append("")
    lines += ["## 图像与复现", "",
              "- [5D 训练前后对照图](qnn_5d_saltpepper_training_comparison.png)，同名 SVG 为矢量版。",
              "- [8D 训练前后对照图](qnn_8d_saltpepper_training_comparison.png)，同名 SVG 为矢量版。",
              "- [全部模型噪声感知训练后的对照图](qnn_5d8d_saltpepper_noise_aware_comparison.png)，同名 SVG 为矢量版。", "",
              f"结果目录：`{run_dir.resolve()}`。`results.json` 含每个种子和噪声重复的原始指标、汇总和配对增益；"
              "`runs/` 保留 checkpoint、训练历史以及验证／测试预测；`feature_cache.npz` 与增广安排文件支持重放。", "",
              f"核验：{audit['replayed_checkpoints']} 个 checkpoint 全部重放，{audit['verified_metric_rows']} 行指标逐项核对，预测最大重放误差为 {audit['maximum_prediction_replay_error']:.1e}。"
              "本次代码检查中，独立逐门矩阵对照、梯度有限差分、特征对齐、噪声概率与共享训练协议等 30 项单元测试通过。", "",
              "在项目根目录运行（目标目录必须不存在或为空）：", "", "```powershell",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/run_5d8d_saltpepper_noise_aware.py --output-dir outputs/qnn_5d8d_saltpepper_noise_aware_reproduction",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/audit_5d8d_saltpepper_noise_aware.py --run-dir outputs/qnn_5d8d_saltpepper_noise_aware_reproduction",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/summarize_5d8d_saltpepper_noise_aware.py --run-dir outputs/qnn_5d8d_saltpepper_noise_aware_reproduction --outdir outputs/qnn_5d8d_saltpepper_noise_aware_reproduction/figures",
              "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=ROOT/"outputs/qnn_5d8d_saltpepper_noise_aware")
    parser.add_argument("--outdir",type=Path,default=ROOT/"docs")
    parser.add_argument("--replace",action="store_true")
    args = parser.parse_args()
    protocol, results, audit = (read(args.run_dir/name) for name in ("protocol.json","results.json","audit.json"))
    assert protocol["status"] == "complete" and not protocol["smoke"]
    assert audit["status"] == "passed" and audit["results_sha256"] == sha256(args.run_dir/"results.json")
    assert audit["protocol_sha256"] == sha256(args.run_dir/"protocol.json")
    stems = ["qnn_5d_saltpepper_training_comparison", "qnn_8d_saltpepper_training_comparison", "qnn_5d8d_saltpepper_noise_aware_comparison"]
    report_path = args.outdir/"qnn_5d8d_saltpepper_noise_aware_report.md"
    targets = [args.outdir/f"{stem}.{ext}" for stem in stems for ext in ("png","svg")] + [report_path]
    if not args.replace and any(p.exists() for p in targets):
        raise FileExistsError("Figure/report exists; inspect before using --replace")
    args.outdir.mkdir(parents=True,exist_ok=True)
    manifest = {"results_sha256":sha256(args.run_dir/"results.json"), "protocol_sha256":sha256(args.run_dir/"protocol.json"),
                "generator_sha256":sha256(Path(__file__)), "figures":{}}
    for stem, dimension in zip(stems,(5,8,None)):
        fig, records = plot(results["summary"],protocol,dimension)
        outputs = []
        for ext in ("png","svg"):
            path = args.outdir/f"{stem}.{ext}"
            fig.savefig(path,dpi=300,facecolor="white")
            outputs.append({"path":str(path.resolve()),"sha256":sha256(path)})
            print(path)
        manifest["figures"][stem] = {"series":records,"outputs":outputs}
        plt.close(fig)
    report_path.write_text(report(protocol,results,audit,args.run_dir),encoding="utf-8")
    manifest["report"] = {"path":str(report_path.resolve()),"sha256":sha256(report_path)}
    write_json(args.run_dir/"figure_manifest.json",manifest)
    print(report_path)


if __name__ == "__main__":
    main()
