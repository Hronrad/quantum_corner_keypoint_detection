# 相位 QPP 与 Schmidt-QPP：16／25 参数公平比较实验

完成日期：2026-10-23。本报告对应新运行的受控实验，不是初稿 Table 6 的原始检查点复现。

## 1. 先看结论

在统一归一化谱信息的主对照中，16p 下 Schmidt−相位的 F1 均值差为 +0.000 个百分点；25p 下 Schmidt−相位的 F1 均值差为 +0.000 个百分点。具体均值、种子波动和配对差异见下表，不能用初稿 0.9279 / 0.9181 替换本次结果。

全部 80 次运行在各自验证阈值下对 1500 个测试 patch 的分类预测完全一致，F1 均为 **0.873846**。这不是小数位舍入造成的；输出概率和排序仍有不同，已通过检查点回放核验。

排序指标并非完全相同：主对照中 Schmidt 的平均 AP 在 16 参数下高出 0.9682 个百分点；在 25 参数下只高出 0.0176 个百分点。相位逐层模型扩展读出后，AP 从 0.913231 提升至 0.922735，但 F1 没有改变。

因此，本次结果**不支持 Schmidt-QPP 在匹配条件下具有 F1 优势**；较清晰的差异是 16 参数逐层相位模型的排序波动较大，而更丰富的读出能减小这一差距。这个结论仅适用于本次归一化谱基准。

这次同时匹配了每个参数预算下的量子变分层、读出观测量、分类头、初始化和训练更新次数。原路线仍存在上传次数差异，因此另外运行了同为单次编码、同为逐层上传的严格对照。它们才用于检查上传次数固定后的编码差异。

## 2. 为什么要重新设计对照

初稿中 Schmidt-QPP 为 25 参数，而相位数据重上传模型为 16 参数。直接比较无法排除读出规模和参数量的影响。此外，原相位模型使用未归一化谱的坐标变换，而纯 Schmidt 状态只保留谱比例，原始输入名称相同不等于有效输入信息相同。

本次所有模型只接收同一数组 `[mu1, mu2]`，没有总能量旁路，没有原始 lambda、Harris 响应等额外输入。

## 3. 编码、参数和线路

### 3.1 两种编码获得相同的信息

$$\mu_i=\frac{\lambda_i}{\lambda_1+\lambda_2},\qquad \mu_1+\mu_2=1.$$

先将谱截断为非负并降序排列。总能量不超过 `1e-8` 时，两模型统一映射为 `[1,0]`。该约定也把近零背景与秩一谱映射为相同表示。

相位编码使用确定映射 `phi_j = pi * mu_j`，按执行顺序在各比特上施加 `Ry(phi_j)`、`Rz(phi_j)`。无需拟合标准化器，也不做裁剪。

$$U_{\rm phase}(\mu)=\bigotimes_{j=1}^{2}[R_z(\pi\mu_j)R_y(\pi\mu_j)].$$

Schmidt 编码使用：

$$U_{\rm S}(\mu)=\operatorname{CNOT}_{0\to1}\,[R_y(2\operatorname{atan2}(\sqrt{\mu_2},\sqrt{\mu_1}))\otimes I],$$

$$U_{\rm S}(\mu)|00\rangle=\sqrt{\mu_1}|00\rangle+\sqrt{\mu_2}|11\rangle.$$

注意：本次相位模型改为归一化谱输入；并非把原始相位模型的结果原封不动搬来比较。

### 3.2 16 和 25 参数如何匹配

所有配置均为 2 比特、2 个变分层。每层每比特依次执行可训练 `Rz-Ry-Rz`，随后使用 `CNOT(0→1)`。量子线路可训练角度始终为 `2×2×3=12`。

| 预算 | 读出向量维数 | 量子角度 | 线性头权重及偏置 | 总参数 |
|---|---:|---:|---:|---:|
| 16 参数 | 3 | 12 | 3+1 | 16 |
| 25 参数 | 12 | 12 | 12+1 | 25 |

16 参数读出为 `[ZI, IZ, ZZ]`。25 参数在此基础上加入 `[XI,YI,IX,IY,XX,YY,(XY+YX)/2,(XZ+ZX)/2,(YZ+ZY)/2]`。两编码在同一预算使用完全相同、同顺序的观测量。分类头均为线性加偏置，再经 sigmoid。

25−16 的实验操纵是**扩展读出及其线性头**，不是增加变分层，也不是孤立地增加无用途参数。参数量为名义可训练标量数，不等于可辨识自由度；量子线路可能存在冗余。

### 3.3 上传次数也做了匹配

- 主四组：相位模型逐层上传；Schmidt 模型只初始化一次；各运行 16 和 25 参数版本，保留原路线的定义。
- 单次上传严格对照：两者都只在第一层前编码一次。
- 逐层上传严格对照：两者都在每层前施加对应输入酉算符。
- Schmidt 逐层上传是对现有量子态重复施加 `U_S(mu)`，**不测量、不重置，也不是每层重新覆盖为初始 Schmidt 态**。这是额外构造的上传方式对照，不应冒充初稿的原 Schmidt 模型。

## 4. 完全共享的训练与评估协议

- 数据：`data/feature_dataset_extended.npz`；SHA-256：`aad6a2f7691346a073a78eaf27e6894ce4028f97a26bd077f30ad8f6e3a25b3b`。
- 训练／验证／测试：4500／1500／1500 个 patch，分别来自 180／60／60 幅图像；三组源图像 ID 无交集。
- 各集合正样本比例均为 20%；L/T/X 合并为正类，任务为干净图像候选 patch 二分类。
- 训练种子：`17, 29, 41, 53, 67, 79, 97, 113, 131, 149`；8 配置 × 10 种子，共 80 次训练。
- 每个种子共享初始线路角度；同预算下共享读出头初值。16 参数模型的初始 3 个读出权重是 25 参数模型的前 3 个。
- Adam，学习率 0.01，batch size 256；固定 60 轮，每组 1080 次更新。相同种子使用相同 minibatch 顺序；没有早停。
- 加权 BCE 损失，正类权重由训练集得到（本次为 4）。
- 仅用验证集选择最大 AP 的检查点；AP 精确并列时选验证加权 BCE 更低者。
- 仅用验证集精确搜索最佳 F1 阈值；并列取较低阈值。所有训练和检查点选择完成后，才统一评估测试集。
- PR-AUC 沿用仓库的 **average precision（AP）** 定义：`sum(delta recall × precision)`，不是梯形积分。相同分数分组处理，避免 tie 排序偏差。
- 均值 ± 样本标准差按训练种子汇总；配对差异固定相同种子。bootstrap 95% 区间仅描述固定测试集上的训练种子变动，不是对新图像泛化误差的置信保证，也不据此宣称统计显著量子优势。

## 5. 主四组实验结果

| 模型 | 参数 | F1（均值 ± SD） | PR-AUC/AP（均值 ± SD） |
|---|---:|---:|---:|
| 相位 QPP 16p (逐层上传) | 16 | 0.873846 ± 0.000000 | 0.913231 ± 0.009387 |
| Schmidt-QPP 16p (单次) | 16 | 0.873846 ± 0.000000 | 0.922912 ± 0.000001 |
| 相位 QPP 25p (逐层上传) | 25 | 0.873846 ± 0.000000 | 0.922735 ± 0.000394 |
| Schmidt-QPP 25p (单次) | 25 | 0.873846 ± 0.000000 | 0.922912 ± 0.000000 |

![主四组结果](../outputs/phase_schmidt_parameter_matched/parameter_matched_main.png)

注意：主四组匹配了参数与读出，但上传次数不同；不能只凭本表把差异全部归因于初始编码。

## 6. 上传次数一致时的严格对照

| 上传方式 | 编码 | 参数 | F1（均值 ± SD） | PR-AUC/AP（均值 ± SD） |
|---|---|---:|---:|---:|
| 单次 | phase | 16 | 0.873846 ± 0.000000 | 0.922619 ± 0.000497 |
| 单次 | schmidt | 16 | 0.873846 ± 0.000000 | 0.922912 ± 0.000001 |
| 单次 | phase | 25 | 0.873846 ± 0.000000 | 0.922892 ± 0.000041 |
| 单次 | schmidt | 25 | 0.873846 ± 0.000000 | 0.922912 ± 0.000000 |
| 逐层 | phase | 16 | 0.873846 ± 0.000000 | 0.913231 ± 0.009387 |
| 逐层 | schmidt | 16 | 0.873846 ± 0.000000 | 0.922912 ± 0.000000 |
| 逐层 | phase | 25 | 0.873846 ± 0.000000 | 0.922735 ± 0.000394 |
| 逐层 | schmidt | 25 | 0.873846 ± 0.000000 | 0.922912 ± 0.000000 |

![上传次数匹配对照](../outputs/phase_schmidt_parameter_matched/parameter_matched_upload_controls.png)

## 7. 配对差异与参数扩展效果

差值统一为模型 A 减模型 B；单位为百分点。下表包括原路线、上传次数匹配以及同模型 25−16 参数的配对差异。

| 对照 | A | B | 指标 | 平均差（百分点） | 种子 bootstrap 95% 区间 | A胜／平／B胜 |
|---|---|---|---|---:|---|---|
| native_routes | schmidt_16p_once | phase_16p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| native_routes | schmidt_16p_once | phase_16p_each_layer | pr_auc | +0.9682 | [+0.4244, +1.5299] | 10/0/0 |
| matched_once | schmidt_16p_once | phase_16p_once | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| matched_once | schmidt_16p_once | phase_16p_once | pr_auc | +0.0293 | [+0.0001, +0.0614] | 7/2/1 |
| matched_each_layer | schmidt_16p_each_layer | phase_16p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| matched_each_layer | schmidt_16p_each_layer | phase_16p_each_layer | pr_auc | +0.9681 | [+0.4243, +1.5299] | 10/0/0 |
| native_routes | schmidt_25p_once | phase_25p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| native_routes | schmidt_25p_once | phase_25p_each_layer | pr_auc | +0.0176 | [+0.0000, +0.0414] | 2/8/0 |
| matched_once | schmidt_25p_once | phase_25p_once | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| matched_once | schmidt_25p_once | phase_25p_once | pr_auc | +0.0020 | [+0.0000, +0.0049] | 2/8/0 |
| matched_each_layer | schmidt_25p_each_layer | phase_25p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| matched_each_layer | schmidt_25p_each_layer | phase_25p_each_layer | pr_auc | +0.0177 | [+0.0000, +0.0414] | 3/7/0 |
| budget_25_minus_16 | phase_25p_once | phase_16p_once | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| budget_25_minus_16 | phase_25p_once | phase_16p_once | pr_auc | +0.0273 | [+0.0000, +0.0585] | 3/6/1 |
| budget_25_minus_16 | phase_25p_each_layer | phase_16p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| budget_25_minus_16 | phase_25p_each_layer | phase_16p_each_layer | pr_auc | +0.9505 | [+0.3988, +1.5202] | 10/0/0 |
| budget_25_minus_16 | schmidt_25p_once | schmidt_16p_once | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| budget_25_minus_16 | schmidt_25p_once | schmidt_16p_once | pr_auc | -0.0001 | [-0.0001, -0.0000] | 0/6/4 |
| budget_25_minus_16 | schmidt_25p_each_layer | schmidt_16p_each_layer | f1 | +0.0000 | [+0.0000, +0.0000] | 0/10/0 |
| budget_25_minus_16 | schmidt_25p_each_layer | schmidt_16p_each_layer | pr_auc | +0.0000 | [+0.0000, +0.0000] | 1/9/0 |

## 8. 结果解释和不能推出的结论

一个辅助诊断是直接把归一化次特征值 `mu2` 当作分数，只在验证集选阈值，不训练分类器。其测试 F1 为 0.873846，AP 为 0.922912。这个诊断不参与量子模型调参，只帮助判断模型是否形成了超出简单谱排序的决策。

该诊断的混淆矩阵为 TP=284、FP=66、FN=16、TN=1134；Precision=0.811429、Recall=0.946667。预测一致性检查如下：

| 模型 | 与 mu2 阈值分类的测试预测一致率（种子平均） |
|---|---:|
| phase_16p_once | 100.0000% |
| phase_16p_each_layer | 100.0000% |
| phase_25p_once | 100.0000% |
| phase_25p_each_layer | 100.0000% |
| schmidt_16p_once | 100.0000% |
| schmidt_16p_each_layer | 100.0000% |
| schmidt_25p_once | 100.0000% |
| schmidt_25p_each_layer | 100.0000% |

需要保留以下限制：

1. 本次是统一归一化谱信息下的公平性补充，不能替换初稿 Table 6 的原始谱结果，也不能和旧噪声实验直接横向拼表。归一化去掉了总梯度能量，任务信息本身已经改变。
2. 参数匹配不等于门数、深度和测量预算完全相同。单次编码时相位／Schmidt 分别有 16／13 个单比特门、2／3 个 CNOT；逐层上传时分别为 20／14 个单比特门、2／4 个 CNOT（未编译、未约消）。
3. 12 个读出量比 3 个读出量需要更丰富的测量。实验使用 CPU 精确态矢量和理想期望值，没有 shots、硬件噪声或真机成本测试。
4. 所有配置使用相同固定超参数，未分别进行充分超参数搜索；这是一项统一预算基准，不是证明各路线已达到最佳性能。
5. 10 个训练种子仍使用同一图像划分；SD 很小或为零，只表示这些种子的指标相同，不代表对所有数据分布稳定。模型预测一致也不意味着所有量子模型理论等价。
6. 对单次 Schmidt 编码，后续与输入无关的酉变换和线性读出，使 logit 可写成 `a + b*(mu1-mu2) + c*2*sqrt(mu1*mu2)` 的形式。因此增加读出不一定带来新的输入函数类型；但这不是对逐层数据上传模型的同一限制。
7. AP 约 `1e-6` 或更小的差异不解释为实际优势，浮点精度及近似并列分数会影响极小的排序差异。bootstrap 表中即使某个极小差异的区间不跨零，也不能据此宣传有意义的提升。
8. 不使用 `F1/参数量` 作为主要公平性指标，也不从本实验推导量子加速、经典优势或编码的普遍优越性。
9. 本次没有重现初稿的 F1 差距，但不能反推初稿差距一定完全来自多出的 9 个参数：原始输入映射、实现和训练协议也不同。归因必须限定在本次实际控制的变量内。

## 9. 验证、运行环境与文件

- 已从磁盘重新加载并回放 80 个检查点；测试概率、预测、指标和验证阈值均与保存记录一致。
- 已验证数据哈希、训练脚本哈希、模型代码哈希、图像隔离、参数数量及各组更新次数一致。
- 新增及相关测试：22 项通过；除依赖 scikit-learn 的旧指标模块外，现有可运行测试为 26 passed、2 skipped（旧示例原始数据未解压）。完整测试收集因当前环境缺少 scikit-learn 被阻断；本实验实现不依赖该库。
- Python 3.12.13；NumPy 2.4.4；PyTorch 2.12.1+cu132；CPU 1 线程；正式实验耗时 472.1 秒。

代码：

- `scripts/run_phase_schmidt_matched_comparison.py`：完整训练、验证选择、测试、配对汇总与绘图。
- `scripts/summarize_phase_schmidt_matched.py`：检查点回放验证与中文报告生成。
- `qpp_corner_qnn_github_package/src/qpp_corner/matched_encoding.py`：共享结构的两编码模型。
- `qpp_corner_qnn_github_package/tests/test_matched_encoding.py` 和 `test_matched_protocol.py`：参数／线路／指标／隔离测试。

结果目录：[outputs/phase_schmidt_parameter_matched](../outputs/phase_schmidt_parameter_matched/)。

- `protocol.json`：固定协议、数据审计、来源哈希及门数。
- `results.json`、`raw_results.csv`、`summary.csv`、`paired_differences.csv`：逐种子结果、汇总与配对差异。
- `shared_inputs.npz`：所有模型共用的归一化谱、标签和源图像 ID。
- `runs/seed_*/模型名/`：权重、60 轮训练历史、验证与测试预测。
- `verification.json`：检查点回放审计和 mu2 辅助诊断。
- `parameter_matched_main.png` 和 `parameter_matched_upload_controls.png`：结果图。
- 权重 `.pt` 受到仓库现有 `.gitignore` 规则忽略；本地已保留。如需上传完整复现包，需另行选择归档方式。

复现命令（在项目内层根目录执行；输出目录非空时脚本会拒绝覆盖）：

```powershell
D:\anaconda\envs\qsnn\python.exe scripts/run_phase_schmidt_matched_comparison.py --output-dir outputs/phase_schmidt_parameter_matched_rerun
D:\anaconda\envs\qsnn\python.exe scripts/summarize_phase_schmidt_matched.py --output-dir outputs/phase_schmidt_parameter_matched_rerun --report-path docs/phase_schmidt_parameter_matched_rerun.md
```

小规模实现检查可运行 `run_phase_schmidt_matched_comparison.py --smoke`。它使用分层小样本，只用于流程验证，不能作为正式结果。
