"""Audit saved Gaussian-noise experiments and export plots plus a Chinese report.

Does not train, tune, or select models. Replays each frozen checkpoint and
checks every stored validation/test prediction and threshold before reporting.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_qpp_schmidt_gaussian_noise_aware import (
    ROOT, MODELS, REGIMES, build_model, mixed_validation, predict, transform,
    metrics, select_threshold, sha256, write_json, summarize, paired_gains,
)

LABELS = {"phase_16p":"Phase QPP-QNN (16p)","schmidt_25p":"Schmidt-QPP QNN (25p)",
          "phase_25p":"Phase QPP-QNN (25p control)"}
CN = {"phase_16p":"相位 QPP-QNN 16 参数","schmidt_25p":"Schmidt-QPP 25 参数",
      "phase_25p":"相位 QPP-QNN 25 参数读出对照"}
COLORS = {"phase_16p":"#7054bd","schmidt_25p":"#168777","phase_25p":"#356eb5"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(output):
    torch.set_num_threads(1)
    protocol=read_json(output/"protocol.json")
    if protocol["status"]!="complete":
        raise RuntimeError("Training/test run is not complete")
    assert sha256(protocol["data_path"])==protocol["data_sha256"]
    assert sha256(output/"feature_cache.npz")==protocol["feature_cache_sha256"]
    for source,digest in protocol["source_sha256"].items():
        assert sha256(ROOT/source)==digest, f"Source changed: {source}"
    manifest=read_json(output/"checkpoint_manifest.json")
    for entry in manifest:
        assert sha256(output/entry["path"])==entry["sha256"]
    cache=np.load(output/"feature_cache.npz",allow_pickle=False)
    meta=read_json(output/"feature_cache_metadata.json")
    training=read_json(output/"training_summary.json")
    results=read_json(output/"results.json")
    seen=[]
    for split in ("train","val","test"):
        ids=set(cache[f"{split}_ids"].tolist())
        assert all(not ids & other for other in seen)
        seen.append(ids)
    raw_lookup={(r["model"],r["regime"],r["seed"],r["threshold_policy"],r["sigma"],r["noise_seed"]):r for r in results["raw"]}
    assert len(raw_lookup)==len(results["raw"])
    steps=protocol["epochs"]*math.ceil(protocol["splits"]["train"]["samples"]/protocol["batch_size"])
    max_error,checked_rows=0.,0
    for index,info in enumerate(training,1):
        model_id,regime,seed=info["model"],info["regime"],info["seed"]
        assert info["steps"]==steps and info["epochs"]==protocol["epochs"]
        other=next(t for t in training if t["model"]==model_id and t["seed"]==seed and t["regime"]!=regime)
        assert info["initial_parameters_sha256"]==other["initial_parameters_sha256"]
        run_dir=output/"runs"/f"seed_{seed}"/f"{model_id}_{regime}"
        payload=torch.load(run_dir/"best_model.pt",map_location="cpu",weights_only=False)
        assert payload["info"]==info
        model=build_model(model_id,seed)
        model.load_state_dict(payload["state_dict"])
        assert sum(p.numel() for p in model.parameters())==info["parameters"]
        val=np.load(run_dir/"validation_predictions.npz",allow_pickle=False)
        mixed_x,mixed_y=mixed_validation(cache["val_bank"],cache["val_labels"])
        for prefix,values,labels,policy in (
            ("clean",cache["val_bank"][0],cache["val_labels"],"clean_val"),
            ("mixed",mixed_x,mixed_y,"mixed_val")):
            _,scores=predict(model,transform(values,model_id,protocol["normalizer"]))
            np.testing.assert_array_equal(labels,val[prefix+"_labels"])
            np.testing.assert_allclose(scores,val[prefix+"_scores"],atol=1e-12,rtol=0)
            assert select_threshold(labels,scores)[0]==info["thresholds"][policy]
            max_error=max(max_error,float(np.max(np.abs(scores-val[prefix+"_scores"]))))
        test=np.load(run_dir/"test_predictions.npz",allow_pickle=False)
        np.testing.assert_array_equal(test["labels"],cache["test_labels"])
        for condition,(values,spec) in enumerate(zip(cache["test_bank"],meta["test"])):
            assert spec["sigma"]==test["sigmas"][condition]
            assert spec["noise_seed"]==test["noise_seeds"][condition]
            _,scores=predict(model,transform(values,model_id,protocol["normalizer"]))
            np.testing.assert_allclose(scores,test["scores"][condition],atol=1e-12,rtol=0)
            max_error=max(max_error,float(np.max(np.abs(scores-test["scores"][condition]))))
            for policy,threshold in info["thresholds"].items():
                row=raw_lookup[(model_id,regime,seed,policy,spec["sigma"],spec["noise_seed"])]
                assert row["threshold"]==threshold
                for key,value in metrics(cache["test_labels"],scores,threshold).items():
                    assert abs(row[key]-value)<1e-12
                checked_rows+=1
        if index%6==0:
            print(f"Replayed {index}/{len(training)} checkpoints",flush=True)
    assert checked_rows==len(results["raw"])
    assert summarize(results["raw"])==results["summary"]
    assert paired_gains(results["raw"])==results["paired_gains"]
    verification={"checkpoints_replayed":len(training),"test_metric_rows_verified":checked_rows,
                  "maximum_probability_replay_error":max_error,"source_image_disjoint":True,
                  "same_updates_per_training":steps,"paired_clean_noise_initialization":True,
                  "data_sources_and_checkpoints_sha256_passed":True,"thresholds_validation_only_and_frozen":True,
                  "summary_and_paired_gains_recomputed":True}
    write_json(output/"verification.json",verification)
    cache.close()
    return protocol,results,verification


def rows_for(summary,model,regime,policy=None):
    policy=policy or ("clean_val" if regime=="clean" else "mixed_val")
    return sorted([r for r in summary if r["model"]==model and r["regime"]==regime and r["threshold_policy"]==policy],key=lambda r:r["sigma"])


def curve(ax,rows,metric,label,color,aware,style=None):
    x=np.array([r["sigma"] for r in rows])
    y=np.array([r[metric+"_mean"] for r in rows])
    sd=np.array([r[metric+"_std"] for r in rows])
    ax.plot(x,y,color=color,lw=2.1,ls=style or ("-" if aware else "--"),
            marker="D" if aware else "o",markersize=4.4,
            markerfacecolor=color if aware else "white",label=label,zorder=3)
    ax.fill_between(x,np.maximum(0,y-sd),np.minimum(1,y+sd),color=color,alpha=.10,zorder=2)


def decorate(ax,metric,train_max,test_max):
    ax.set_ylim(0,1.02)
    ax.set_xlim(-.004,test_max+.004)
    ax.set_xlabel(r"Gaussian noise standard deviation $\sigma$ (pixel range 0–1)")
    ax.set_ylabel("F1" if metric=="f1" else "PR-AUC (average precision)")
    ax.set_title("Fixed-threshold F1" if metric=="f1" else "Threshold-independent PR-AUC",fontsize=12)
    if test_max>train_max:
        ax.axvspan(train_max,test_max+.004,color="#65758a",alpha=.055,zorder=0)
        ax.axvline(train_max,color="#8b97a4",ls=":",lw=1)
    ax.grid(alpha=.2)
    ax.spines[["top","right"]].set_visible(False)


def save_pair(summary,protocol,destination,stem,title,models,regimes):
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.0))
    for ax,metric in zip(axes,("f1","pr_auc")):
        for model in models:
            for regime in regimes:
                label=LABELS[model]+(" · noise-aware" if regime=="noise_aware" else " · clean-trained")
                curve(ax,rows_for(summary,model,regime),metric,label,COLORS[model],regime=="noise_aware")
        decorate(ax,metric,max(protocol["train_sigmas"]),max(protocol["test_sigmas"]))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.035),ncol=2,frameon=False,fontsize=9)
    fig.suptitle(title,fontsize=15,y=.985)
    fig.text(.5,.917,"Mean ± training-seed SD after averaging noise repeats; one frozen threshold per model.",ha="center",fontsize=9,color="#4b5563")
    fig.text(.5,.012,"Shaded x-region: beyond noise-aware training range. Clean-trained uses clean validation; noise-aware uses mixed validation.",ha="center",fontsize=8,color="#4b5563")
    fig.tight_layout(rect=(0,.16,1,.90))
    for suffix in ("png","svg"):
        fig.savefig(destination/f"{stem}.{suffix}",dpi=220,facecolor="white",metadata={"Description":"Independent new Gaussian image-noise experiment; not archived manuscript checkpoints."})
    plt.close(fig)


def save_threshold_control(summary,protocol,destination):
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.0))
    configs=[("clean","clean_val","Clean training + clean-val threshold","#808b9c",False,"--"),
             ("clean","mixed_val","Clean training + mixed-val threshold","#d89532",False,":"),
             ("noise_aware","clean_val","Noise-aware + clean-val threshold","#5489bd",True,"-."),
             ("noise_aware","mixed_val","Noise-aware + mixed-val threshold","#168777",True,"-")]
    for ax,model in zip(axes,("phase_16p","schmidt_25p")):
        for regime,policy,label,color,aware,style in configs:
            curve(ax,rows_for(summary,model,regime,policy),"f1",label,color,aware,style)
        decorate(ax,"f1",max(protocol["train_sigmas"]),max(protocol["test_sigmas"]))
        ax.set_title(LABELS[model],fontsize=12)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.035),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Threshold calibration control: the same frozen checkpoints",fontsize=15,y=.985)
    fig.text(.5,.917,"Each threshold is selected once on validation, never separately for each test noise level.",ha="center",fontsize=9)
    fig.text(.5,.012,"Changing only the threshold leaves PR-AUC unchanged; training regimes also differ in checkpoint-validation distribution.",ha="center",fontsize=8,color="#4b5563")
    fig.tight_layout(rect=(0,.16,1,.90))
    for suffix in ("png","svg"):
        fig.savefig(destination/f"qpp_schmidt_gaussian_threshold_control.{suffix}",dpi=220,facecolor="white")
    plt.close(fig)


def format_score(row,metric):
    return f"{row[metric+'_mean']:.4f} ± {row[metric+'_std']:.4f}"


def write_report(protocol,results,verification,destination,output):
    summary=results["summary"]
    lookup={(r["model"],r["regime"],r["threshold_policy"],r["sigma"]):r for r in summary}
    def get(model,regime,sigma,policy=None):
        return lookup[(model,regime,policy or ("clean_val" if regime=="clean" else "mixed_val"),sigma)]
    focus=[s for s in (0.,.04,.08,.10,.20) if s in protocol["test_sigmas"]]
    lines=["# QPP-QNN 与 Schmidt-QPP 高斯噪声及噪声感知训练实验", "",
           "本实验比较两比特相位 QPP-QNN 与仅谱 Schmidt-QPP 在高斯图像噪声下的 F1 和 PR-AUC 曲线，并评估混合噪声训练后的变化。主对照使用现有路线的相位 16 参数模型与 Schmidt 25 参数模型；额外的相位 25 参数读出对照用于检查参数量与读出维度的影响。这是重新训练的新实验，不是初稿 Figure 6、噪声表或超导真机检查点的复现。", "",
           "## 主要结果", "",
           "主曲线比较完整的两种流程：干净训练加干净验证选择，与噪声感知训练加混合验证选择。因此收益包括训练、检查点选择与阈值适配，不能全部解释为训练数据增广的单独效果。所有测试强度共用同一个冻结检查点与阈值，没有逐强度微调。", "",
           "| 模型 | 高斯 σ | 干净训练 F1 | 噪声感知 F1 | F1 变化百分点 | 干净训练 AP | 噪声感知 AP | AP 变化百分点 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in ("phase_16p","schmidt_25p"):
        for sigma in focus:
            clean,aware=get(model,"clean",sigma),get(model,"noise_aware",sigma)
            lines.append(f"| {CN[model]} | {sigma:g} | {clean['f1_mean']:.4f} | {aware['f1_mean']:.4f} | {100*(aware['f1_mean']-clean['f1_mean']):+.2f} | {clean['pr_auc_mean']:.4f} | {aware['pr_auc_mean']:.4f} | {100*(aware['pr_auc_mean']-clean['pr_auc_mean']):+.2f} |")
    lines += ["", "以上变化是绝对百分点，不是相对百分比。跨训练种子的配对变化与标准差保存在 `paired_gains.csv`；图中阴影是先平均噪声重复、再计算训练种子间标准差，不是置信区间。", "",
              "## 如何解读这组结果", ""]
    if .10 in protocol["test_sigmas"]:
        pc,pa=get("phase_16p","clean",.10),get("phase_16p","noise_aware",.10)
        recal=get("phase_16p","clean",.10,"mixed_val")
        same_clean=get("phase_16p","noise_aware",.10,"clean_val")
        lines += [
            f"在 σ=0.10，相位 QPP 的主流程 F1 从 {pc['f1_mean']:.4f} 变为 {pa['f1_mean']:.4f}，AP 从 {pc['pr_auc_mean']:.4f} 变为 {pa['pr_auc_mean']:.4f}。AP 的变化不可能由阈值调整单独产生，反映了重新训练和相应检查点选择后排序函数的变化。", "",
            f"但 F1 的变化不能全部归功于噪声训练：不更新干净模型参数，只把阈值改为混合验证阈值，F1 已达到 {recal['f1_mean']:.4f}；完整噪声适配流程为 {pa['f1_mean']:.4f}。如果噪声感知模型也使用自身的干净验证阈值，则该点 F1 为 {same_clean['f1_mean']:.4f}。这几项是不同适配流程的对照，不是可以直接相加的因果贡献分解。", ""]
    if .08 in protocol["test_sigmas"]:
        sc,sa=get("schmidt_25p","clean",.08),get("schmidt_25p","noise_aware",.08)
        s0c,s0a=get("schmidt_25p","clean",0.),get("schmidt_25p","noise_aware",0.)
        s0clean=get("schmidt_25p","noise_aware",0.,"clean_val")
        scope="恢复幅度有限" if sa["f1_mean"]<.5 else "有一定恢复"
        lines += [
            f"Schmidt-QPP 在这套固定 {protocol['epochs']} 轮协议下的 F1 {scope}。σ=0.08 时，F1 为 {sc['f1_mean']:.4f} → {sa['f1_mean']:.4f}，AP 为 {sc['pr_auc_mean']:.4f} → {sa['pr_auc_mean']:.4f}。噪声感知结果的种子间波动也应保留，不能只挑选恢复最好的种子；这里没有证明该模型在充分调优后的性能上限。", "",
            f"干净测试上的代价也需要报告：Schmidt 主流程 F1 从 {s0c['f1_mean']:.4f} 变为 {s0a['f1_mean']:.4f}，AP 从 {s0c['pr_auc_mean']:.4f} 变为 {s0a['pr_auc_mean']:.4f}。对同一噪声感知检查点，改用干净验证阈值可得到 F1 {s0clean['f1_mean']:.4f}，说明主流程干净 F1 损失有相当部分来自阈值的取舍，但 AP 损失不能由改阈值修复。", ""]
    if .20 in protocol["test_sigmas"]:
        p_end,s_end=get("phase_16p","noise_aware",.20),get("schmidt_25p","noise_aware",.20)
        prevalence=protocol["splits"]["test"]["positive_fraction"]
        lines += [
            f"在训练范围外 σ=0.20，噪声感知相位／Schmidt 的 F1 分别为 {p_end['f1_mean']:.4f}／{s_end['f1_mean']:.4f}，AP 分别为 {p_end['pr_auc_mean']:.4f}／{s_end['pr_auc_mean']:.4f}。测试正例比例为 {prevalence:.0%}，全部预测为正的 F1 就是 {2*prevalence/(1+prevalence):.4f}；因此接近这一水平的 F1 不能被解读为良好的抗噪声能力。", ""]
    lines += ["适合论文的主线是分别报告排序质量、固定阈值分类表现与校准收益，并说明纯谱表示的边界，而不是宣称两种模型经过噪声训练后都恢复到干净水平。", "",
              "## 曲线图", "",
              "### 训练前后总览", "", "![训练前后 F1 和 PR-AUC](qpp_schmidt_gaussian_training_comparison.png)", "",
              "### 仅干净训练", "", "![干净训练曲线](qpp_schmidt_gaussian_clean.png)", "",
              "### 噪声感知训练", "", "![噪声感知训练曲线](qpp_schmidt_gaussian_noise_aware.png)", "",
              "### 25 参数读出对照", "", "![25 参数对照](qpp_schmidt_gaussian_25p_control.png)", "",
              "25 参数对照匹配了量子旋转角数量、观测量集合与读出头参数量，但没有匹配编码保留的信息、上传次数与门数。相位模型保留原始谱经标准化后的能量信息，纯 Schmidt 只保留归一化谱比例。它不是严格的信息匹配编码优劣证明。", "",
              "### 阈值校准对照", "", "![冻结模型的阈值对照](qpp_schmidt_gaussian_threshold_control.png)", "",
              "对每个最终模型分别保存干净验证阈值和混合验证阈值。对干净训练模型，只改用混合验证阈值的曲线不涉及任何参数更新；对同一检查点，调整阈值不改变 AP。", "",
              "## 实验协议", "",
              f"- 数据：`data/feature_dataset_extended.npz`，SHA256 `{protocol['data_sha256']}`。",
              f"- 训练／验证／测试分别为 {protocol['splits']['train']['samples']}／{protocol['splits']['val']['samples']}／{protocol['splits']['test']['samples']} 个候选 patch，来自 {protocol['splits']['train']['source_images']}／{protocol['splits']['val']['source_images']}／{protocol['splits']['test']['source_images']} 张互不重叠的源图像。正样本比例均为 {protocol['splits']['train']['positive_fraction']:.0%}。",
              "- 噪声施加于强度范围 `[0,1]` 的完整图像：`clip(I + σz, 0, 1)`，`z ~ N(0,1)`，再提取相同位置的 9×9 patch 和结构张量谱。σ 是裁剪前噪声的标准差；裁剪后的有效噪声不再是严格零均值高斯。标签与候选位置不变。",
              f"- 测试 σ：{protocol['test_sigmas']}。训练噪声 σ：{protocol['train_sigmas']}。超过训练上界的测试点属于噪声强度外推。",
              f"- 噪声感知训练为从相同初始化重新训练，并非从干净检查点继续微调。每张训练源图像每轮以 50% 概率选干净版本，否则均匀选择训练 σ 和 {protocol['train_noise_views']} 个独立缓存噪声实现之一。同一图像的所有 patch 使用同一版本。每轮仍只使用原有数量的 patch。",
              "- 噪声由 split、噪声种子和源图像编号独立确定。各模型共用同一份图像噪声；同一重复在不同 σ 下复用标准高斯场，形成配对强度扫描。训练、验证和测试使用独立噪声命名空间。",
              "- 相位输入角 `φ = π clip((λ-mean_train)/std_train,-3,3)/3`，标准化器只拟合干净训练集，并在所有训练与测试条件下冻结。Schmidt 使用 `μ=λ/sum(λ)`，总能量不超过 `1e-8` 时按当前实现置 `μ=[1,0]`。",
              f"- 两比特、两层；Adam 学习率 {protocol['learning_rate']}，batch size {protocol['batch_size']}，每次固定训练 {protocol['epochs']} 轮／{verification['same_updates_per_training']} 次更新，不提前停止。使用正类加权 BCE，权重由训练标签比例确定。",
              f"- 训练种子：{protocol['training_seeds']}；非零测试噪声种子：{protocol['noise_seeds']}。干净测试每个模型只评估一次，不复制为多个噪声重复。",
              "- 同一模型的干净／噪声感知版本具有完全相同初始参数、mini-batch 顺序和训练步数；不同模型共享初始量子角度，对应观测量的初始头权重也匹配。",
              "- 干净训练按干净验证 AP 选择检查点；噪声感知训练按 50% 干净、50% 均匀训练噪声的混合验证 AP 选择检查点。AP 在 `1e-12` 内并列时取更低验证 BCE。混合验证中的干净复制只是用于配权，不是新增独立样本。",
              "- F1 阈值在相应验证集全部唯一分数上精确选择；并列取最低阈值。每个冻结阈值用于整条测试曲线，绝不依据测试标签选阈值。全部训练与模型选择完成后才进行测试推理。",
              "- PR-AUC 使用非插值 average precision：`AP = Σ ΔRecall × Precision`，同分数组合处理；不是梯形积分 AUC。F1 为 `2TP/(2TP+FP+FN)`。",
              "- 实验为 CPU 精确态矢量仿真，不含有限 shots、量子门噪声或超导硬件读出噪声。", "",
              "## 完整主曲线数值", ""]
    configurations=[("phase_16p","clean"),("phase_16p","noise_aware"),("schmidt_25p","clean"),("schmidt_25p","noise_aware")]
    for metric,title in (("f1","F1"),("pr_auc","PR-AUC 即 AP")):
        lines += [f"### {title}", "", "| σ | 相位干净训练 | 相位噪声感知 | Schmidt 干净训练 | Schmidt 噪声感知 |", "|---:|---:|---:|---:|---:|"]
        for sigma in protocol["test_sigmas"]:
            lines.append("| "+f"{sigma:g}"+" | "+" | ".join(format_score(get(m,r,sigma),metric) for m,r in configurations)+" |")
        lines += [""]
    lines += ["## 25 参数相位读出对照数值", "",
              "| σ | 干净训练 F1 | 噪声感知 F1 | 干净训练 AP | 噪声感知 AP |", "|---:|---:|---:|---:|---:|"]
    for sigma in protocol["test_sigmas"]:
        clean,aware=get("phase_25p","clean",sigma),get("phase_25p","noise_aware",sigma)
        lines.append(f"| {sigma:g} | {format_score(clean,'f1')} | {format_score(aware,'f1')} | {format_score(clean,'pr_auc')} | {format_score(aware,'pr_auc')} |")
    lines += ["", "## 解释边界", "",
              "主图比较的是各模型的完整训练与验证适配流程。若某些噪声点没有改善或出现干净性能损失，也保留在图中；不能预设噪声感知训练必然有效。该实验没有包含 MLP，因此不能据此证明量子相对经典优势。", "",
              "纯 Schmidt 编码丢失总梯度能量，低能量各向同性噪声可以被归一化为接近均衡谱。噪声感知训练只能调整现有表示上的决策函数，不能恢复已经丢失的能量信息；这一表示限制应与具体模型的训练结果一起考虑。", "",
              "这是固定源图像划分下的训练与噪声重复。种子标准差不是新图像总体的置信区间，也没有在此进行多重比较校正或统计显著性检验。", "",
              "## 文件与复现", "",
              f"- 完整输出目录：`{output.resolve()}`。",
              "- `protocol.json`：冻结协议、版本、数据与源码哈希。",
              "- `feature_cache.npz`、`feature_cache_metadata.json`：三个划分的谱、标签、源图像编号、位置及全部噪声输入。",
              "- `augmentation_schedule_seed_*.npz`：逐轮、逐源图像的训练噪声版本选择。",
              "- `runs/`：每个训练种子的检查点、每轮记录、验证和测试逐样本概率。",
              "- `raw_results.csv`、`summary.csv`、`paired_gains.csv`、`results.json`：全量指标、统计量、训练前后配对变化。",
              f"- `verification.json`：{verification['checkpoints_replayed']} 个检查点回放、{verification['test_metric_rows_verified']} 行测试指标重算；最大概率回放误差 {verification['maximum_probability_replay_error']:.3g}。",
              "", "在项目根目录运行：", "", "```powershell",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/run_qpp_schmidt_gaussian_noise_aware.py --output-dir outputs/qpp_schmidt_gaussian_noise_aware_rerun",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/summarize_qpp_schmidt_gaussian_noise_aware.py --output-dir outputs/qpp_schmidt_gaussian_noise_aware_rerun --docs-dir outputs/qpp_schmidt_gaussian_noise_aware_rerun/report",
              "```", "",
              "训练脚本拒绝覆盖非空输出目录。`--smoke` 自动使用独立的 `_smoke` 目录、缩小数据并减少轮数，其结果不能当作正式实验。所有 SVG 与 PNG 同源导出。", ""]
    if protocol["smoke"]:
        lines.insert(2,"**仅用于实现检查的 SMOKE 试运行，不是正式实验结果。**\n")
    (destination/"qpp_schmidt_gaussian_noise_aware_report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/qpp_schmidt_gaussian_noise_aware")
    parser.add_argument("--docs-dir",type=Path,default=ROOT/"docs")
    parser.add_argument("--replace",action="store_true",help="Regenerate this experiment's existing derived plots/report.")
    args=parser.parse_args()
    if not args.replace and (args.docs_dir/"qpp_schmidt_gaussian_noise_aware_report.md").exists():
        raise FileExistsError("Report already exists; use a new --docs-dir or --replace.")
    protocol,results,verification=audit(args.output_dir)
    if protocol["smoke"] and args.docs_dir.resolve()==(ROOT/"docs").resolve():
        raise ValueError("Smoke results cannot be exported to the main docs directory")
    args.docs_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"path","svg.hashsalt":"qpp-gaussian-noise-aware"})
    for stem,title,models,regimes in (
        ("qpp_schmidt_gaussian_training_comparison","Gaussian robustness before and after noise-aware training",("phase_16p","schmidt_25p"),REGIMES),
        ("qpp_schmidt_gaussian_clean","Gaussian robustness: clean-trained models",("phase_16p","schmidt_25p"),("clean",)),
        ("qpp_schmidt_gaussian_noise_aware","Gaussian robustness: noise-aware-trained models",("phase_16p","schmidt_25p"),("noise_aware",)),
        ("qpp_schmidt_gaussian_25p_control","Readout control: 25 parameters and 12 observables in both models",("phase_25p","schmidt_25p"),REGIMES)):
        save_pair(results["summary"],protocol,args.docs_dir,stem,title,models,regimes)
    save_threshold_control(results["summary"],protocol,args.docs_dir)
    write_report(protocol,results,verification,args.docs_dir,args.output_dir)
    print(json.dumps(verification,indent=2))
    print(args.docs_dir/"qpp_schmidt_gaussian_noise_aware_report.md")


if __name__=="__main__":
    main()
