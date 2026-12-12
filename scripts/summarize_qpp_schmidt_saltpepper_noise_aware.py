"""Replay salt-and-pepper checkpoints, verify the unchanged protocol and plot.

No model training or test-based selection is performed by this report script.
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

from run_qpp_schmidt_saltpepper_noise_aware import (
    ROOT, MODELS, REGIMES, PRESERVED_FIELDS, build_model, predict, transform,
    metrics, sha256, write_json, summarize, paired_gains, rename_level,
)
from run_qpp_schmidt_gaussian_noise_aware import mixed_validation, select_threshold, training_schedule
from summarize_qpp_schmidt_gaussian_noise_aware import LABELS, CN, COLORS, curve, format_score


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(output):
    torch.set_num_threads(1)
    protocol = read_json(output / "protocol.json")
    if protocol["status"] != "complete" or protocol["noise_kind"] != "salt_and_pepper":
        raise ValueError("A completed salt-and-pepper experiment is required")
    assert sha256(protocol["data_path"]) == protocol["data_sha256"]
    assert sha256(output / "feature_cache.npz") == protocol["feature_cache_sha256"]
    for source, digest in protocol["source_sha256"].items():
        assert sha256(ROOT / source) == digest, f"Source changed: {source}"
    for entry in read_json(output / "checkpoint_manifest.json"):
        assert sha256(output / entry["path"]) == entry["sha256"]
    cache = np.load(output / "feature_cache.npz", allow_pickle=False)
    meta = read_json(output / "feature_cache_metadata.json")
    training = read_json(output / "training_summary.json")
    results = read_json(output / "results.json")
    assert len(training) == len(protocol["training_seeds"]) * len(MODELS) * len(REGIMES)
    seen = []
    for split in ("train", "val", "test"):
        ids = set(cache[f"{split}_ids"].tolist())
        assert all(not ids & other for other in seen)
        seen.append(ids)
    raw_lookup = {(r["model"], r["regime"], r["seed"], r["threshold_policy"], r["p"], r["noise_seed"]): r for r in results["raw"]}
    assert len(raw_lookup) == len(results["raw"])
    steps = protocol["epochs"] * math.ceil(protocol["splits"]["train"]["samples"] / protocol["batch_size"])
    reference_dir = Path(protocol["reference_dir"])
    assert sha256(reference_dir / "protocol.json") == protocol["reference_protocol_sha256"]
    reference = read_json(reference_dir / "protocol.json")
    matched_clean, matched_schedules = 0, 0
    if not protocol["smoke"]:
        for field in PRESERVED_FIELDS:
            assert protocol[field] == reference[field], f"Protocol mismatch: {field}"
        assert protocol["train_probabilities"] == reference["train_sigmas"]
        assert protocol["test_probabilities"] == reference["test_sigmas"]
        with np.load(reference_dir / "feature_cache.npz", allow_pickle=False) as original:
            for split in ("train", "val", "test"):
                for field in ("spectrum", "labels", "ids", "centers"):
                    np.testing.assert_array_equal(cache[f"{split}_{field}"], original[f"{split}_{field}"])
                np.testing.assert_array_equal(cache[f"{split}_bank"][0], original[f"{split}_bank"][0])
    for seed in protocol["training_seeds"]:
        _, ids, choices = training_schedule(cache["train_ids"], seed, protocol["epochs"], len(cache["train_bank"]))
        with np.load(output / f"augmentation_schedule_seed_{seed}.npz", allow_pickle=False) as schedule:
            np.testing.assert_array_equal(ids, schedule["image_ids"])
            np.testing.assert_array_equal(choices, schedule["view_by_epoch_image"])
        if not protocol["smoke"]:
            with np.load(reference_dir / f"augmentation_schedule_seed_{seed}.npz", allow_pickle=False) as original:
                np.testing.assert_array_equal(ids, original["image_ids"])
                np.testing.assert_array_equal(choices, original["view_by_epoch_image"])
            matched_schedules += 1
    max_error, checked_rows = 0., 0
    for index, info in enumerate(training, 1):
        model_id, regime, seed = info["model"], info["regime"], info["seed"]
        assert info["steps"] == steps and info["epochs"] == protocol["epochs"]
        other = next(t for t in training if t["model"] == model_id and t["seed"] == seed and t["regime"] != regime)
        assert info["initial_parameters_sha256"] == other["initial_parameters_sha256"]
        relative = Path("runs") / f"seed_{seed}" / f"{model_id}_{regime}"
        run_dir = output / relative
        payload = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
        assert payload["info"] == info
        model = build_model(model_id, seed)
        model.load_state_dict(payload["state_dict"])
        assert sum(p.numel() for p in model.parameters()) == info["parameters"]
        if not protocol["smoke"] and regime == "clean":
            previous = torch.load(reference_dir / relative / "best_model.pt", map_location="cpu", weights_only=False)
            for name, value in payload["state_dict"].items():
                torch.testing.assert_close(value, previous["state_dict"][name], rtol=0, atol=0)
            for key in ("initial_parameters_sha256", "best_epoch", "best_validation_ap", "steps"):
                assert info[key] == previous["info"][key]
            assert info["thresholds"]["clean_val"] == previous["info"]["thresholds"]["clean_val"]
            matched_clean += 1
        with np.load(run_dir / "validation_predictions.npz", allow_pickle=False) as val:
            mixed_x, mixed_y = mixed_validation(cache["val_bank"], cache["val_labels"])
            for prefix, values, labels, policy in (
                ("clean", cache["val_bank"][0], cache["val_labels"], "clean_val"),
                ("mixed", mixed_x, mixed_y, "mixed_val"),
            ):
                _, scores = predict(model, transform(values, model_id, protocol["normalizer"]))
                np.testing.assert_array_equal(labels, val[prefix + "_labels"])
                np.testing.assert_allclose(scores, val[prefix + "_scores"], atol=1e-12, rtol=0)
                assert select_threshold(labels, scores)[0] == info["thresholds"][policy]
                max_error = max(max_error, float(np.max(np.abs(scores - val[prefix + "_scores"]))))
        with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as test:
            np.testing.assert_array_equal(test["labels"], cache["test_labels"])
            for condition, (values, spec) in enumerate(zip(cache["test_bank"], meta["test"])):
                assert spec["p"] == test["probabilities"][condition]
                assert spec["noise_seed"] == test["noise_seeds"][condition]
                _, scores = predict(model, transform(values, model_id, protocol["normalizer"]))
                np.testing.assert_allclose(scores, test["scores"][condition], atol=1e-12, rtol=0)
                max_error = max(max_error, float(np.max(np.abs(scores - test["scores"][condition]))))
                for policy, threshold in info["thresholds"].items():
                    row = raw_lookup[(model_id, regime, seed, policy, spec["p"], spec["noise_seed"])]
                    assert row["threshold"] == threshold
                    for key, value in metrics(cache["test_labels"], scores, threshold).items():
                        assert abs(row[key] - value) < 1e-12
                    checked_rows += 1
        if index % 6 == 0:
            print(f"Replayed {index}/{len(training)} checkpoints", flush=True)
    assert checked_rows == len(results["raw"])
    assert summarize(results["raw"]) == results["summary"]
    assert paired_gains(results["raw"]) == results["paired_gains"]
    verification = {
        "checkpoints_replayed": len(training), "test_metric_rows_verified": checked_rows,
        "maximum_probability_replay_error": max_error, "source_image_disjoint": True,
        "same_updates_per_training": steps, "paired_clean_noise_initialization": True,
        "data_sources_and_checkpoints_sha256_passed": True, "thresholds_validation_only_and_frozen": True,
        "summary_and_paired_gains_recomputed": True,
        "gaussian_reference_shared_protocol_matched": not protocol["smoke"],
        "gaussian_reference_clean_checkpoints_identical": matched_clean,
        "gaussian_reference_augmentation_schedules_identical": matched_schedules,
    }
    write_json(output / "verification.json", verification)
    cache.close()
    return protocol, results, verification


def rows_for(summary, model, regime, policy=None):
    policy = policy or ("clean_val" if regime == "clean" else "mixed_val")
    rows = sorted([r for r in summary if r["model"] == model and r["regime"] == regime and r["threshold_policy"] == policy], key=lambda r: r["p"])
    # Shared drawing routine only; exported data and labels consistently use p.
    return rename_level(rows, "p", "sigma")


def decorate(ax, metric, protocol):
    train_max, test_max = max(protocol["train_probabilities"]), max(protocol["test_probabilities"])
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-.004, test_max + .004)
    ax.set_xlabel(r"Salt-and-pepper corruption probability $p$ (total salt + pepper)")
    ax.set_ylabel("F1" if metric == "f1" else "PR-AUC (average precision)")
    ax.set_title("Fixed-threshold F1" if metric == "f1" else "Threshold-independent PR-AUC", fontsize=12)
    if test_max > train_max:
        ax.axvspan(train_max, test_max + .004, color="#65758a", alpha=.055, zorder=0)
        ax.axvline(train_max, color="#8b97a4", ls=":", lw=1)
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)


def finish_figure(fig, axes, destination, stem, title, threshold_control=False):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .035), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=14, y=.985)
    subtitle = "Each threshold is selected once on validation, never separately for each test noise level." if threshold_control else "Mean ± training-seed SD after averaging noise repeats; one frozen threshold per model."
    footer = "Changing only the threshold leaves PR-AUC unchanged; checkpoint-selection distributions also differ by training regime." if threshold_control else "Shaded x-region: beyond noise-aware training range. Clean-trained uses clean validation; noise-aware uses mixed validation."
    fig.text(.5, .917, subtitle, ha="center", fontsize=9, color="#4b5563")
    fig.text(.5, .012, footer, ha="center", fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, .16, 1, .90))
    for suffix in ("png", "svg"):
        fig.savefig(destination / f"{stem}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def save_plots(summary, protocol, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "qpp-saltpepper-noise-aware"})
    for stem, title, models, regimes in (
        ("training_comparison", "Salt-and-pepper robustness before and after noise-aware training", ("phase_16p", "schmidt_25p"), REGIMES),
        ("clean", "Salt-and-pepper robustness: clean-trained models", ("phase_16p", "schmidt_25p"), ("clean",)),
        ("noise_aware", "Salt-and-pepper robustness: noise-aware-trained models", ("phase_16p", "schmidt_25p"), ("noise_aware",)),
        ("25p_control", "Readout control: 25 parameters and 12 observables in both models", ("phase_25p", "schmidt_25p"), REGIMES),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
        for ax, metric in zip(axes, ("f1", "pr_auc")):
            for model in models:
                for regime in regimes:
                    label = LABELS[model] + (" · noise-aware" if regime == "noise_aware" else " · clean-trained")
                    curve(ax, rows_for(summary, model, regime), metric, label, COLORS[model], regime == "noise_aware")
            decorate(ax, metric, protocol)
        finish_figure(fig, axes, destination, "qpp_schmidt_saltpepper_" + stem, title)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    configs = [
        ("clean", "clean_val", "Clean training + clean-val threshold", "#808b9c", False, "--"),
        ("clean", "mixed_val", "Clean training + mixed-val threshold", "#d89532", False, ":"),
        ("noise_aware", "clean_val", "Noise-aware + clean-val threshold", "#5489bd", True, "-."),
        ("noise_aware", "mixed_val", "Noise-aware + mixed-val threshold", "#168777", True, "-"),
    ]
    for ax, model in zip(axes, ("phase_16p", "schmidt_25p")):
        for regime, policy, label, color, aware, style in configs:
            curve(ax, rows_for(summary, model, regime, policy), "f1", label, color, aware, style)
        decorate(ax, "f1", protocol)
        ax.set_title(LABELS[model], fontsize=12)
    finish_figure(fig, axes, destination, "qpp_schmidt_saltpepper_threshold_control", "Threshold calibration control: the same frozen checkpoints", True)


def write_report(protocol, results, verification, destination, output):
    summary = results["summary"]
    lookup = {(r["model"], r["regime"], r["threshold_policy"], r["p"]): r for r in summary}

    def get(model, regime, p, policy=None):
        return lookup[(model, regime, policy or ("clean_val" if regime == "clean" else "mixed_val"), p)]

    lines = [
        "# QPP-QNN 与 Schmidt-QPP 椒盐噪声及噪声感知训练实验", "",
        "本实验保持上一轮高斯实验的模型、数据划分、初始化、训练预算、训练版本选择日程和验证规则不变，仅把图像噪声替换为椒盐噪声。比较相位 QPP-QNN 16 参数、仅谱 Schmidt-QPP 25 参数，并保留相位 25 参数读出对照。", "",
        "椒盐强度 p 表示像素被选中污染的总概率，置黑和置白各占 p/2；并不是每一种噪声各占 p。沿用上一轮强度网格的数值，不意味着相同 p 与高斯 σ 具有相同扰动能量或难度。", "",
        "## 训练前后主要结果", "",
        "主流程比较干净训练加干净验证选择，与噪声感知训练加混合验证选择。这里的收益同时包含训练、检查点选择与阈值适配，不能全部归因于训练数据增广。", "",
        "| 模型 | p | 干净训练 F1 | 噪声感知 F1 | F1 变化百分点 | 干净训练 AP | 噪声感知 AP | AP 变化百分点 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("phase_16p", "schmidt_25p"):
        for p in (v for v in (0., .02, .04, .08, .10, .20) if v in protocol["test_probabilities"]):
            c, a = get(model, "clean", p), get(model, "noise_aware", p)
            lines.append(f"| {CN[model]} | {p:g} | {c['f1_mean']:.4f} | {a['f1_mean']:.4f} | {100*(a['f1_mean']-c['f1_mean']):+.2f} | {c['pr_auc_mean']:.4f} | {a['pr_auc_mean']:.4f} | {100*(a['pr_auc_mean']-c['pr_auc_mean']):+.2f} |")
    lines += ["", "变化量是绝对百分点，不是相对百分比。每个点先在同一训练种子内平均噪声重复，再对训练种子求均值和样本标准差。图中阴影不是置信区间。", ""]
    if not protocol["smoke"]:
        lines += interpretation(get, protocol)
    lines += ["## 曲线图", ""]
    for stem, title in (("training_comparison", "训练前后 F1 和 PR-AUC 总览"), ("clean", "仅干净训练"), ("noise_aware", "噪声感知训练"), ("25p_control", "25 参数读出对照"), ("threshold_control", "阈值校准对照")):
        lines += [f"### {title}", "", f"![{title}](qpp_schmidt_saltpepper_{stem}.png)", ""]
    lines += [
        "## 保持不变的实验条件", "",
        f"训练／验证／测试为 {protocol['splits']['train']['samples']}／{protocol['splits']['val']['samples']}／{protocol['splits']['test']['samples']} 个候选 patch，来自 {protocol['splits']['train']['source_images']}／{protocol['splits']['val']['source_images']}／{protocol['splits']['test']['source_images']} 张互不重叠的源图像；各划分正例占比 20%。标签和候选位置固定。原图像保持不变，噪声仅在内存中施加后缓存提取特征。", "",
        f"- 数据文件：`data/feature_dataset_extended.npz`；SHA256 `{protocol['data_sha256']}`。",
        f"- 训练种子：{protocol['training_seeds']}；非零测试噪声种子：{protocol['noise_seeds']}。",
        f"- 训练 p：{protocol['train_probabilities']}；测试 p：{protocol['test_probabilities']}。p 超过 0.10 为强度外推，没有增加 0.03 测试点来匹配旧稿示例。",
        f"- 两比特、两层；Adam，学习率 {protocol['learning_rate']}，batch size {protocol['batch_size']}，固定 {protocol['epochs']} 轮，每次 {verification['same_updates_per_training']} 次更新。加权 BCE 的正类权重为 4。",
        f"- 噪声感知模型从与对应干净模型相同的初始参数重新训练，并非继续微调。每张训练源图像每轮以 50% 概率选干净版本，否则均匀选择训练强度和 {protocol['train_noise_views']} 个缓存噪声实现之一；同图所有 patch 使用同一版本，每轮样本量不增加。",
        "- 所有模型共用相同噪声图像、逐图像增广日程和 mini-batch 顺序；训练、验证、测试的噪声使用独立命名空间。",
        "- 相位模型输入仍为 φ=π clip((λ−mean_train)/std_train,−3,3)/3，标准化器只拟合干净训练集。Schmidt 仍用 μ=λ/sum(λ)；谱能量不超过 1e−8 时按现有实现取 μ=[1,0]。",
        "- 干净模型按干净验证 AP 选择检查点；噪声感知模型按 50% 干净加 50% 均匀训练噪声的混合验证 AP 选择检查点，AP 并列时取更低验证 BCE。混合验证中的干净复制仅用于配权，不是独立新样本。",
        "- 对每个冻结检查点，分别保存干净验证和混合验证上的最优 F1 阈值，并列取最低阈值。每条测试曲线使用同一个阈值，绝不按测试噪声强度或测试标签调参。全部训练及模型选择完成后才开始测试推理。",
        "- F1=2TP/(2TP+FP+FN)。PR-AUC 沿用非插值 average precision，即 AP=Σ ΔRecall×Precision，对同分数组合处理；不是梯形积分 AUC。",
        "- 精确态矢量 CPU 仿真，不包含有限 shots、量子门噪声或超导硬件读出噪声。", "",
        "## 椒盐图像噪声的定义", "",
        "对每张完整的 [0,1] 图像生成两个独立的逐像素均匀随机场 u 和 v。若 u<p，则当 v<0.5 时置 1，否则置 0；若 u≥p 则保持原值。之后在原候选位置提取 9×9 patch，重新计算结构张量的 λ1、λ2。", "",
        "同一图像、划分和噪声种子在所有 p 下使用同一对随机场，因此较弱噪声的污染位置是较强噪声的子集，已污染像素的黑白极性不变。这是配对强度扫描，而不是每个点重新换一张随机噪声图。原像素本来就是 0 或 1 时，随机置为相同值仍算被选中污染，因此实际发生数值改变的比例可能低于 p。", "",
        "## 完整主曲线", "",
    ]
    configs = [("phase_16p", "clean"), ("phase_16p", "noise_aware"), ("schmidt_25p", "clean"), ("schmidt_25p", "noise_aware")]
    for metric, title in (("f1", "F1"), ("pr_auc", "PR-AUC 即 AP")):
        lines += [f"### {title}", "", "| p | 相位干净训练 | 相位噪声感知 | Schmidt 干净训练 | Schmidt 噪声感知 |", "|---:|---:|---:|---:|---:|"]
        for p in protocol["test_probabilities"]:
            lines.append("| " + f"{p:g}" + " | " + " | ".join(format_score(get(m, r, p), metric) for m, r in configs) + " |")
        lines += [""]
    lines += ["## 相位 25 参数读出对照", "", "| p | 干净训练 F1 | 噪声感知 F1 | 干净训练 AP | 噪声感知 AP |", "|---:|---:|---:|---:|---:|"]
    for p in protocol["test_probabilities"]:
        c, a = get("phase_25p", "clean", p), get("phase_25p", "noise_aware", p)
        lines.append(f"| {p:g} | {format_score(c, 'f1')} | {format_score(a, 'f1')} | {format_score(c, 'pr_auc')} | {format_score(a, 'pr_auc')} |")
    lines += ["", "这项对照匹配了 25 个参数及 12 个观测量，但没有匹配编码信息、数据上传次数或门数。相位模型保留标准化前原始谱中的能量信息，纯 Schmidt 只保留谱比例，因此不是纯编码方案的完全公平比较。", "",
              "## 验证与复现", "",
              f"回放 {verification['checkpoints_replayed']} 个检查点并重算 {verification['test_metric_rows_verified']} 行测试指标，最大逐样本概率误差为 {verification['maximum_probability_replay_error']:.3g}。与高斯实验相比，{verification['gaussian_reference_clean_checkpoints_identical']} 个干净训练检查点的所有权重逐元素完全一致，{verification['gaussian_reference_augmentation_schedules_identical']} 份逐轮增广日程完全一致。", "",
              f"完整输出目录：`{output.resolve()}`。包含冻结协议 `protocol.json`、特征缓存、逐轮增广日程、检查点、每轮训练记录、逐样本验证／测试预测、`raw_results.csv`、`summary.csv`、`paired_gains.csv`、`results.json` 和 `verification.json`。", "",
              "从项目根目录运行：", "", "```powershell",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/run_qpp_schmidt_saltpepper_noise_aware.py --output-dir outputs/qpp_schmidt_saltpepper_noise_aware_rerun",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/summarize_qpp_schmidt_saltpepper_noise_aware.py --output-dir outputs/qpp_schmidt_saltpepper_noise_aware_rerun --docs-dir outputs/qpp_schmidt_saltpepper_noise_aware_rerun/report",
              "```", "",
              "训练脚本从 `--reference-dir` 指定的已完成高斯协议继承参数并校验数据、源码和运行时版本，拒绝覆盖非空输出目录。`--smoke` 使用独立的小规模试跑目录，不能作为正式实验。", "",
              f"本实验没有加入 MLP，不能据此声称量子相对经典优势；它也不是初稿缺失检查点的复现。结果是固定源图像划分下 {len(protocol['training_seeds'])} 个训练种子和 {len(protocol['noise_seeds'])} 个非零测试噪声重复的统计，种子标准差不是新图像总体的置信区间，未做统计显著性检验。", ""]
    if protocol["smoke"]:
        lines.insert(2, "**仅用于实现检查的 SMOKE 试运行，不是正式实验结果。**\n")
    (destination / "qpp_schmidt_saltpepper_noise_aware_report.md").write_text("\n".join(lines), encoding="utf-8")


def interpretation(get, protocol):
    """Numerical interpretation is generated from the complete frozen sweep."""
    pc, pa = get("phase_16p", "clean", .04), get("phase_16p", "noise_aware", .04)
    sc, sa = get("schmidt_25p", "clean", .04), get("schmidt_25p", "noise_aware", .04)
    lines = ["## 核心结论", "",
             f"在 p=0.04 时，相位 QPP 的 F1 改变量为 {100*(pa['f1_mean']-pc['f1_mean']):+.2f} 个百分点，AP 改变量为 {100*(pa['pr_auc_mean']-pc['pr_auc_mean']):+.2f} 个百分点；Schmidt-QPP 对应为 {100*(sa['f1_mean']-sc['f1_mean']):+.2f} 与 {100*(sa['pr_auc_mean']-sc['pr_auc_mean']):+.2f} 个百分点。两种模型不能合并描述为相同程度的噪声恢复。", ""]
    if pa['pr_auc_mean'] - pc['pr_auc_mean'] > .1 and abs(sa['f1_mean'] - sc['f1_mean']) < .01:
        lines += ["这组椒盐实验适合展示相位 QPP 在噪声感知训练后排序质量的改善，但不支持宣称仅谱 Schmidt-QPP 的 F1 得到明显恢复。Schmidt 的部分 AP 改善还伴随较大的训练种子波动，应保留误差带。", ""]
    lines += ["## 阈值校准与排序质量", ""]
    for model in ("phase_16p", "schmidt_25p"):
        for p in (.04, .10):
            c, a = get(model, "clean", p), get(model, "noise_aware", p)
            calibrated = get(model, "clean", p, "mixed_val")
            lines += [f"{CN[model]} 在 p={p:g} 时，主流程 F1 从 {c['f1_mean']:.4f} 变为 {a['f1_mean']:.4f}，AP 从 {c['pr_auc_mean']:.4f} 变为 {a['pr_auc_mean']:.4f}。不更新干净模型参数、只换成混合验证阈值，F1 为 {calibrated['f1_mean']:.4f}。AP 不受阈值改变影响，其变化说明训练与检查点选择改变了预测排序。", ""]
    lines += ["这些流程的差值不是可以直接相加的因果贡献分解。是否恢复到可用水平，要看绝对 F1、AP 与干净测试表现，而不只是训练前后的相对增幅。", "", "## 干净表现与强噪声边界", ""]
    for model in ("phase_16p", "schmidt_25p"):
        c0, a0, end = get(model, "clean", 0.), get(model, "noise_aware", 0.), get(model, "noise_aware", .20)
        lines += [f"{CN[model]} 的干净 F1 为 {c0['f1_mean']:.4f} → {a0['f1_mean']:.4f}，干净 AP 为 {c0['pr_auc_mean']:.4f} → {a0['pr_auc_mean']:.4f}；训练范围外 p=0.20 的噪声感知 F1/AP 为 {end['f1_mean']:.4f}/{end['pr_auc_mean']:.4f}。", ""]
    phase_clean_policy = get("phase_16p", "noise_aware", 0., "clean_val")
    phase_mixed_policy = get("phase_16p", "noise_aware", 0., "mixed_val")
    lines += [f"相位模型的干净 F1 下降需结合阈值解释：同一个噪声感知检查点，采用自身干净验证阈值时干净 F1 为 {phase_clean_policy['f1_mean']:.4f}，采用混合验证阈值时为 {phase_mixed_policy['f1_mean']:.4f}，AP 则完全相同。这说明主流程干净 F1 的明显下降不能直接等同于排序能力同等程度的退化，而体现了干净与带噪分类目标的阈值取舍。", ""]
    lines += ["正例比例为 20%，全部预测为正的 F1 已有 0.3333，随机排序 AP 的总体基准约为 0.20。接近这些水平的绝对成绩不能解释为良好鲁棒性。纯 Schmidt 归一化丢弃总梯度能量是可能的限制，但这些曲线本身不足以把差异完全归因于表示，也不证明固定 60 轮训练已达到模型性能上限。", ""]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/qpp_schmidt_saltpepper_noise_aware")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--replace", action="store_true", help="Regenerate only this experiment's derived report and plots")
    args = parser.parse_args()
    if not args.replace and (args.docs_dir / "qpp_schmidt_saltpepper_noise_aware_report.md").exists():
        raise FileExistsError("Report exists; choose another --docs-dir or --replace")
    protocol, results, verification = audit(args.output_dir)
    if protocol["smoke"] and args.docs_dir.resolve() == (ROOT / "docs").resolve():
        raise ValueError("Smoke results cannot be exported to the main docs directory")
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    save_plots(results["summary"], protocol, args.docs_dir)
    write_report(protocol, results, verification, args.docs_dir, args.output_dir)
    print(json.dumps(verification, indent=2))
    print(args.docs_dir / "qpp_schmidt_saltpepper_noise_aware_report.md")


if __name__ == "__main__":
    main()
