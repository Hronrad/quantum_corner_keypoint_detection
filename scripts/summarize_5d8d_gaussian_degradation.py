"""Plot audited Gaussian degradation results and write a Chinese report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_5d8d_gaussian_degradation import ROOT, MODELS, mean_sd, sha256, write_json

LABELS = {"5d_qnn": "5D QNN", "5d_mlp": "5D MLP", "8d_qnn": "8D QNN", "8d_mlp": "8D MLP",
          "5d_mlp_clipped": "5D MLP (QNN input mapping)", "8d_mlp_clipped": "8D MLP (QNN input mapping)"}
COLORS = dict(zip(MODELS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(results, model):
    return sorted([r for r in results["summary"] if r["model"] == model], key=lambda r: r["sigma"])


def at(results, model, sigma):
    return next(r for r in selected(results, model) if r["sigma"] == sigma)


def cell(row, metric):
    return f"{row[metric+'_mean']:.4f} ± {row[metric+'_std']:.4f}"


def plot(results, protocol, kind):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.titlesize": 16, "axes.labelsize": 13,
                         "svg.fonttype": "path", "svg.hashsalt": "dense-gaussian-5d8d"})
    if kind == "controls":
        fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
        specs = [(axes[0,i], [f"{dim}d_qnn", f"{dim}d_mlp", f"{dim}d_mlp_clipped"], "f1", f"{dim}D: absolute F1") for i,dim in enumerate((5,8))]
        specs += [(axes[1,i], [f"{dim}d_qnn", f"{dim}d_mlp", f"{dim}d_mlp_clipped"], "f1_retention", f"{dim}D: F1 retention") for i,dim in enumerate((5,8))]
        fig.subplots_adjust(left=.06, right=.98, top=.87, bottom=.20, hspace=.35, wspace=.20)
        title = "Does the input mapping explain slower Gaussian degradation?"
        legend_y, foot_y = .114, [.061, .035]
    else:
        metrics = ["f1"] if kind == "f1" else (["pr_auc", "pr_auc_retention"] if kind == "ap" else ["f1", "f1_retention"])
        fig, axes = plt.subplots(1, len(metrics), figsize=(10,7) if kind == "f1" else (16,6.7), squeeze=False)
        titles = {"f1":"Fixed-threshold F1", "f1_retention":"F1 retention relative to clean", "pr_auc":"Threshold-independent PR-AUC", "pr_auc_retention":"PR-AUC retention relative to clean"}
        specs = [(ax, list(MODELS[:4]), metric, titles[metric]) for ax,metric in zip(axes.flat, metrics)]
        fig.subplots_adjust(left=.085 if kind == "f1" else .055, right=.98, top=.78, bottom=.28, wspace=.22)
        title = "5D/8D QNN versus MLP: Gaussian-noise degradation"
        legend_y, foot_y = .164, [.093,.053]
    fig.suptitle(title, fontsize=21, y=.975)
    fig.text(.5, .918, f"{len(protocol['sigmas'])} noise levels | {len(protocol['training_seeds'])} training seeds × {len(protocol['noise_seeds'])} noise repeats (nonzero levels) | Clean-trained, frozen thresholds",
             ha="center", fontsize=11.2, color="#566171")
    records, handles, labels = [], [], []
    for ax, models, metric, title in specs:
        ax.axvspan(.2, .3, color="#ECEEF1", alpha=.6, zorder=0)
        ax.axvline(.2, color="#9BA4B1", linestyle=":", lw=1.2)
        ymax = 1.02
        for model in models:
            group = selected(results, model)
            x = np.array([r["sigma"] for r in group])
            y = np.array([r[metric+"_mean"] for r in group])
            sd = np.array([r[metric+"_std"] for r in group])
            control = model.endswith("_clipped")
            line, = ax.plot(x,y,color=COLORS[model],lw=2.3,marker="s" if control else "o",
                            linestyle="--" if control else "-",ms=4.6,label=LABELS[model])
            ax.fill_between(x, np.maximum(0,y-sd), y+sd if "retention" in metric else np.minimum(1,y+sd), color=COLORS[model],alpha=.12)
            np.testing.assert_array_equal(line.get_ydata(),y)
            records.append({"panel":title,"model":model,"metric":metric,"sigma":x.tolist(),"mean":y.tolist(),"sd":sd.tolist()})
            if LABELS[model] not in labels:
                handles.append(line)
                labels.append(LABELS[model])
            if "retention" in metric:
                ymax = max(ymax, float(np.max(y+sd))+.03)
        ax.set_title(title,pad=12)
        ax.set_xlim(-.004,.304)
        ax.set_ylim(0,max(1.06,ymax) if "retention" in metric else 1.02)
        ax.set_xticks(np.arange(0,.301,.05))
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.set_xlabel(r"Gaussian noise standard deviation $\sigma$")
        ax.set_ylabel({"f1":"F1","f1_retention":r"F1($\sigma$) / F1(0)","pr_auc":"PR-AUC (average precision)","pr_auc_retention":r"AP($\sigma$) / AP(0)"}[metric])
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(handles,labels,ncol=3 if kind == "controls" else 4,loc="center",bbox_to_anchor=(.5,legend_y),frameon=False,fontsize=10.5 if kind == "controls" else 12)
    footnotes = ["Mean ± training-seed SD after averaging noise repeats. Gray region: additional stress test, excluded from primary [0, 0.20] integral.",
                 "Same 4,500 training / 1,500 test patches; parameters not matched. Retention is computed per seed before averaging."]
    if kind == "f1":
        footnotes = ["Mean ± training-seed SD; gray region is beyond the primary [0, 0.20] comparison range.",
                     "Same 4,500 training / 1,500 test patches; parameters not matched. See companion retention plot."]
    for y,note in zip(foot_y,footnotes):
        fig.text(.5,y,note,ha="center",fontsize=9.6,color="#566171")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [*fig.texts,*fig.legends]
    for ax in axes.flat:
        artists += [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]
    for artist in artists:
        box = artist.get_window_extent(renderer)
        assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height, f"Clipped: {artist}"
    return fig, records


def report(protocol, results, audit, directory):
    seeds = protocol["training_seeds"]
    lines = ["# 5D／8D QNN 与经典 MLP 的高斯噪声退化补测", "",
             "本次重新训练并补测密集噪声曲线，不是对旧三点折线插值。所有模型干净训练，不含噪声感知训练。"
             "问题分为两部分：加噪后谁的绝对性能更高，以及相对各自干净基线谁退化更慢。", "",
             "## 核心结论：预设区间 σ∈[0,0.20]", "",
             "主比较指标是 F1 保留率曲线的区间平均面积，越大表示在该区间内相对自身干净基线的 F1 保留越好。"
             "同时报告绝对 F1、绝对下降量和阈值无关的 AP，不能把保留率较高直接写成整体性能更好或量子优势。", "",
             "| 维度 | 对照 | QNN−MLP 保留率面积（均值 ± SD） | QNN 保留率面积更高的种子数 | QNN−MLP 绝对 F1 面积 |",
             "| --- | --- | ---: | ---: | ---: |"]
    comparisons = results["paired_area_comparisons"]
    for dim in (5,8):
        for baseline in (f"{dim}d_mlp",f"{dim}d_mlp_clipped"):
            r = next(r for r in comparisons if r["baseline"]==baseline and r["metric"]=="f1_retention_area")
            a = next(r for r in comparisons if r["baseline"]==baseline and r["metric"]=="f1_area")
            lines.append(f"| {dim}D | {LABELS[baseline]} | {r['qnn_minus_mlp_mean']:+.4f} ± {r['qnn_minus_mlp_sd']:.4f} | {r['positive_seed_pairs']}/{len(seeds)} | {a['qnn_minus_mlp_mean']:+.4f} ± {a['qnn_minus_mlp_sd']:.4f} |")
    lines += ["", "以上是配对种子差值的描述性统计，不是显著性检验，也不证明每个噪声强度都优于对照。", ""]
    for dim in (5,8):
        q,m = f"{dim}d_qnn",f"{dim}d_mlp"
        r = next(r for r in comparisons if r["baseline"]==m and r["metric"]=="f1_retention_area")
        direction = "更高" if r["qnn_minus_mlp_mean"]>0 else "更低"
        group = [(at(results,q,s),at(results,m,s)) for s in protocol["sigmas"] if 0<s<=.2]
        counts = {k:sum(a[k+"_mean"]>b[k+"_mean"] for a,b in group) for k in ("f1","f1_retention","pr_auc")}
        lines.append(f"- **{dim}D：**QNN 的区间 F1 保留率面积均值比标准 MLP {direction}；"
                     f"20 个非零主测试点中，QNN 保留率均值更高 {counts['f1_retention']} 个，绝对 F1 更高 {counts['f1']} 个，AP 更高 {counts['pr_auc']} 个。")
        if r['qnn_minus_mlp_mean'] > 0 and r['positive_seed_pairs'] == len(seeds):
            lines.append("  配对种子的方向全部一致，支持在本协议和主区间内，固定阈值 F1 的相对退化较慢；仍不能表述为所有指标全面占优或已证明统计显著。")
        elif r['qnn_minus_mlp_mean'] > 0:
            lines.append(f"  只有 {r['positive_seed_pairs']}/{len(seeds)} 个配对种子的方向为正，均值优势尚不足以支持稳定的退化优势。")
    lines += ["", "## 实验设置与旧三点实验的区别", "",
              f"- 高斯标准差：{protocol['sigmas']}；σ=0.25、0.30 为额外压力测试，不参与预先确定的主区间面积比较。",
              f"- 训练种子 {seeds}，噪声种子 {protocol['noise_seeds']}；每个非零强度 {len(protocol['noise_seeds'])} 次噪声重复，干净条件只计算一次。共 {protocol['completed_trainings']} 次训练、{protocol['metric_rows']:,} 行模型／训练种子／噪声视图指标。",
              "- 同一图像级划分：训练 180 张图像／4,500 个 patch，验证 60／1,500，测试 60／1,500；正类均占 20%，patch 为 9×9。没有新增独立原图，噪声重复不等于增加独立测试样本。",
              "- 5D=[Ix,Iy,λ₁,λ₂,R]；8D=[Ix,Iy,Ix²,Iy²,IxIy,λ₁,λ₂,R]，来自同一图像、中心坐标和标签，5D 为对应列子集。",
              "- 模型：5D QNN 5 比特／3 层重上传／51 参数；8D QNN 8 比特／2 层重上传／可训练输入缩放／81 参数；MLP 分别为 5–32–16–1（737 参数）、8–48–24–1（1,633 参数）。",
              f"- 所有模型均训练 {protocol['epochs']} epochs，batch={protocol['batch_size']}，Adam lr={protocol['learning_rate']}，正类权重 4 的 BCE，{audit['equal_optimizer_steps']} 次更新；同一种子下共享 minibatch 顺序。参数量未配平，未针对每种模型独立调参。",
              "- 归一化仅用干净训练集拟合并冻结。QNN 使用 clip(z,−3,3)·π/3；标准 MLP 使用未截断的 z；附加 MLP 控制使用与 QNN 完全相同的输入映射，与标准 MLP 具有相同网络和初始化。",
              "- 噪声加在 [0,1] 完整图像上：Iσ=clip(I+σZ,0,1)，Z∼N(0,1)，之后重提取 patch 和特征。模型之间共用噪声图像；同一噪声种子在各强度复用同一标准正态场。",
              "- checkpoint 按干净验证 AP 选择（每 5 epochs 评估），并列选验证 BCE 更小者；随后在干净验证集上选一次最大 F1 阈值，整条测试曲线冻结。所有模型选择结束后才生成加噪测试特征并测试。",
              "- 与旧实验不同：QNN 不再只用 160／220 个训练样本，而是与 MLP 一致使用 4,500；重新训练全部模型，增加训练轮次及重复次数，采用统一 PyTorch 优化与验证协议。因此不是旧 checkpoint 的连续加点，旧数值不应混入新图。", "",
              "## 如何定义退化较慢", "",
              "对每个训练种子 s，先平均同一 σ 下的噪声重复，得到 Fₛ(σ)。再定义：", "",
              "$$R_s(\\sigma)=\\frac{F_s(\\sigma)}{F_s(0)},\\qquad D_s(\\sigma)=F_s(0)-F_s(\\sigma).$$", "",
              "R 越高表示相对保留越好，D 越低表示绝对损失越小，两者都依赖干净基线。不能只展示其中一个而隐去绝对 F1。", "",
              "$$A_{R,s}=\\frac{1}{0.20}\\int_0^{0.20}R_s(\\sigma)\\,d\\sigma.$$", "",
              "积分用 21 个预定实测点的梯形规则计算，是区间平均保留率，不是 PR-AUC，也不是拟合导数。"
              "按相同种子计算 QNN−MLP 差值，再汇总均值与样本标准差。主图阴影为训练种子间 SD，不是置信区间；"
              "保留率先逐种子相除再平均，不采用均值之比。AP 为按分数并列组计算的非插值 average precision。", "",
              "## 区间面积汇总", "",
              "| 模型 | 干净 F1 | 平均绝对 F1 | 平均 F1 保留率 | 平均 F1 下降量 | 平均 AP |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        values=[]
        for metric in ("f1_area","f1_retention_area","f1_drop_area","pr_auc_area"):
            mean,sd = mean_sd([r[metric] for r in results["integrals_per_seed"] if r["model"]==model])
            values.append(f"{mean:.4f} ± {sd:.4f}")
        lines.append(f"| {LABELS[model]} | {cell(at(results,model,0.),'f1')} | "+" | ".join(values)+" |")
    lines += ["", "## 主要实测点", "",
              "| 维度 | σ | QNN F1 | MLP F1 | QNN F1 保留率 | MLP F1 保留率 | QNN AP | MLP AP |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for dim in (5,8):
        for sigma in (0.,.04,.08,.10,.12,.15,.20,.30):
            q,m = (at(results,f"{dim}d_{kind}",sigma) for kind in ("qnn","mlp"))
            values=[cell(r,metric) for metric in ("f1","f1_retention","pr_auc") for r in (q,m)]
            lines.append(f"| {dim}D | {sigma:.2f} | "+" | ".join(values)+" |")
    lines += ["", "## 结论边界", "",
              "- 与相同输入映射 MLP 的对照用于检查预处理解释，但不能把剩余差异全部归因于量子纠缠；架构、参数量和优化难度仍不同。",
              "- 保留率优势不意味着绝对准确率优势。固定阈值 F1 对分数漂移敏感，必须结合 AP；不存在自动等价的‘量子优势’结论。",
              "- 正类比例为 20% 时，把所有样本都预测为正类的 F1 为 2×0.2/(1+0.2)=1/3。强噪声下约 0.33 的平台不能解释为仍有良好区分能力；相近的平台除以不同干净基线还会产生保留率差异。",
              "- 单一合成数据集划分、5 个训练种子，结果仅覆盖指定噪声定义和强度；未包含新数据划分不确定性、量子 shot 或硬件噪声。",
              "- 像素裁剪会使实际扰动不再是未截断高斯；σ 指裁剪前标准差。不得推广到所有高斯噪声实现或所有经典模型。", "",
              "## 图像、核验与复现", "",
              "- [主图：绝对 F1 与 F1 保留率](qnn_5d8d_gaussian_degradation.png)",
              "- [单张 F1 曲线](qnn_5d8d_gaussian_degradation_f1.png)",
              "- [AP 及 AP 保留率](qnn_5d8d_gaussian_degradation_ap.png)",
              "- [相同输入映射 MLP 控制](qnn_5d8d_gaussian_degradation_controls.png)",
              "- 每张图均附同名 SVG 矢量版。", "",
              f"实验目录：`{directory.resolve()}`。`protocol.json` 在测试前冻结协议；`results.json` 保留全部原始指标、逐种子聚合、积分与配对比较；"
              "`runs/` 保留模型、训练历史、验证及测试预测；`test_feature_cache.npz` 保留加噪后特征。", "",
              f"核验：重放 {audit['replayed_checkpoints']} 个 checkpoint，核对 {audit['verified_metric_rows']} 行指标及全部汇总，最大预测重放误差 {audit['maximum_prediction_replay_error']:.1e}；额外重提取 3 组高斯特征与缓存逐元素一致。", "",
              "```powershell", "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/run_5d8d_gaussian_degradation.py --output-dir outputs/qnn_5d8d_gaussian_degradation_reproduction",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/audit_5d8d_gaussian_degradation.py --run-dir outputs/qnn_5d8d_gaussian_degradation_reproduction",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/summarize_5d8d_gaussian_degradation.py --run-dir outputs/qnn_5d8d_gaussian_degradation_reproduction --outdir outputs/qnn_5d8d_gaussian_degradation_reproduction/figures",
              "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=ROOT/"outputs/qnn_5d8d_gaussian_degradation")
    parser.add_argument("--outdir",type=Path,default=ROOT/"docs")
    parser.add_argument("--replace",action="store_true")
    args=parser.parse_args()
    protocol,results,audit=(read(args.run_dir/name) for name in ("protocol.json","results.json","audit.json"))
    assert protocol["status"]=="complete" and not protocol["smoke"] and audit["status"]=="passed"
    assert audit["results_sha256"]==sha256(args.run_dir/"results.json") and audit["protocol_sha256"]==sha256(args.run_dir/"protocol.json")
    names={"main":"qnn_5d8d_gaussian_degradation","f1":"qnn_5d8d_gaussian_degradation_f1","ap":"qnn_5d8d_gaussian_degradation_ap","controls":"qnn_5d8d_gaussian_degradation_controls"}
    report_path=args.outdir/"qnn_5d8d_gaussian_degradation_report.md"
    targets=[args.outdir/f"{stem}.{ext}" for stem in names.values() for ext in ("png","svg")]+[report_path]
    if not args.replace and any(p.exists() for p in targets):
        raise FileExistsError("Inspect existing outputs before using --replace")
    args.outdir.mkdir(parents=True,exist_ok=True)
    manifest={"results_sha256":sha256(args.run_dir/"results.json"),"generator_sha256":sha256(Path(__file__)),"figures":{}}
    for kind,stem in names.items():
        fig,records=plot(results,protocol,kind)
        artifacts=[]
        for ext in ("png","svg"):
            path=args.outdir/f"{stem}.{ext}"
            fig.savefig(path,dpi=300,facecolor="white")
            artifacts.append({"path":str(path.resolve()),"sha256":sha256(path)})
            print(path)
        plt.close(fig)
        manifest[stem]={"series":records,"artifacts":artifacts}
    report_path.write_text(report(protocol,results,audit,args.run_dir),encoding="utf-8")
    manifest["report"]={"path":str(report_path.resolve()),"sha256":sha256(report_path)}
    write_json(args.run_dir/"figure_manifest.json",manifest)
    print(report_path)


if __name__=="__main__":
    main()
