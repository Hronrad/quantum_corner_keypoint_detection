"""Render legacy-protocol Gaussian results, explicitly disclosing replay limits."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from legacy_noise_metrics import read,write,sha256

ROOT=Path(__file__).resolve().parents[1]
MODELS=("5d_qnn","5d_mlp","8d_qnn","8d_mlp")
LABELS=("5D QNN","5D MLP","8D QNN","8D MLP")
COLORS=("#1f77b4","#ff7f0e","#2ca02c","#d62728")


def group(results,model):
    return sorted([r for r in results['rows'] if r['model']==model],key=lambda r:r['sigma'])


def plot(results,kind):
    metrics=['f1','f1_retention'] if kind=='main' else ['pr_auc' if kind=='ap' else 'f1']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':14,
                         'svg.fonttype':'path','svg.hashsalt':'legacy-gaussian-5d8d'})
    fig,axes=plt.subplots(1,len(metrics),figsize=(16,6.7) if len(metrics)==2 else (10,7),squeeze=False)
    fig.subplots_adjust(left=.06 if len(metrics)==2 else .09,right=.98,top=.79,bottom=.30,wspace=.22)
    fig.suptitle('5D/8D Gaussian-noise degradation: legacy protocol',fontsize=20 if len(metrics)==2 else 18,y=.97)
    fig.text(.5,.91,'Reconstructed clean-trained models | Seed 37 | One fixed clean-validation threshold per model',
             ha='center',fontsize=11 if len(metrics)==2 else 10.4,color='#566171')
    records=[]
    for ax,metric in zip(axes.flat,metrics):
        for model,label,color in zip(MODELS,LABELS,COLORS):
            rows=group(results,model)
            x=[r['sigma'] for r in rows]
            y=[r[metric] for r in rows]
            line,=ax.plot(x,y,'o-',lw=2.5,ms=5,color=color,label=label)
            np.testing.assert_array_equal(line.get_xdata(),x)
            np.testing.assert_array_equal(line.get_ydata(),y)
            records.append({'model':model,'metric':metric,'sigma':x,'value':y})
        ax.set_xlim(-.004,.304)
        ax.set_ylim(0,1.06)
        ax.set_xticks(np.arange(0,.301,.05))
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.set_xlabel(r'Gaussian noise standard deviation $\sigma$')
        ax.set_ylabel({'f1':'F1','pr_auc':'PR-AUC (average precision)','f1_retention':r'F1($\sigma$) / F1(0)'}[metric])
        ax.set_title({'f1':'Fixed-threshold F1','pr_auc':'Threshold-independent PR-AUC','f1_retention':'F1 retention relative to clean'}[metric],fontsize=16,pad=14)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='center',bbox_to_anchor=(.5,.182),frameon=False,fontsize=12)
    notes=[
        'QNN: 160 / 220 training samples, 14 epochs; MLP: 4,500 training samples. Shared test: 1,500 patches.',
        'QNN reproduces archived F1 at 0, 0.04, 0.08. MLP is retrained; archived checkpoint not recovered.',
        'Single-run measurements, no error bands. MLP F1 differs from archived anchors by up to 0.0266.',
    ]
    for y,note in zip((.108,.067,.026),notes):
        fig.text(.5,y,note,ha='center',fontsize=9.5 if len(metrics)==2 else 8.6,color='#566171')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    artists=[*fig.texts,*fig.legends]
    for ax in axes.flat:
        artists += [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]
        assert len(ax.lines)==4 and not ax.collections
    for artist in artists:
        box=artist.get_window_extent(renderer)
        assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,f'Clipped: {artist}'
    return fig,records


def report(protocol,results,audit,directory):
    lines=['# 旧版设置下的 5D／8D Gaussian 噪声退化重建','',
           '## 实验性质与复现边界','',
           '这是按旧椒盐扫描设置重建模型后进行的 23 点高斯实测，不是对旧三点结果插值，也未使用新版 4,500 样本 QNN 的权重。'
           '旧权重缺失，因此不能称为对原 checkpoint 直接追加测试。没有替换任何旧结果文件。','',
           '- QNN：使用存档训练子集和相同归一化参数；两个模型在 σ=0、0.04、0.08 的 F1 均与旧存档一致，AP 差异在浮点舍入量级。',
           '- MLP：恢复原 sklearn 算法及超参数，在当前已有 Python 环境重新训练。原权重和软件版本未存档，三个参照点并非逐点精确复现，最大 F1 偏差为 0.0266（约 2.66 个百分点）。不能断言具体由某个库版本导致。',
           '- 所有曲线均使用本次实际预测；旧值只用于下方事后核对，不用于选择模型、阈值或修改曲线。','',
           '## 旧版协议','',
           '| 项目 | 5D QNN | 8D QNN | 同维度 MLP |','| --- | --- | --- | --- |',
           '| 训练样本 | 160 | 220 | 4,500 |',
           '| checkpoint 验证样本 | 80 | 100 | sklearn 默认训练损失收敛规则 |',
           '| 训练设置 | 14 epochs，batch 24，Adam 0.01 | 同左 | max_iter 350，batch 128，Adam 0.003 |',
           '| 结构 | 5 比特，3 层，RY/RZ 重上传，CNOT 环，全部 Z 读出 | 8 比特，2 层，可训练输入缩放，Z 和相邻 ZZ 读出 | 5–32–16–1／8–48–24–1，ReLU |',
           '| checkpoint 规则 | 小验证集固定 0.5 阈值 F1 最优；并列保留最早 | 同左 | 默认 tol、n_iter_no_change 等收敛设置 |',
           '| 分类阈值 | 在完整 1,500 干净验证样本上选择最大 F1 | 同左 | 同左 |','',
           '- 随机种子为 37；QNN 带正类权重 4 的 BCE，MLP 为原版不加类权重的损失，保留 sklearn 默认正则化。此处是忠实恢复旧协议，不是等样本、等参数或等优化预算比较。',
           '- QNN 使用存档 5D／8D 子集文件，不重新随机抽样。训练 DataLoader 和验证 DataLoader 保留原全局 RNG 消耗顺序；归一化与存档逐元素一致。',
           '- QNN 线路由已通过独立逐门矩阵和梯度测试的等价 PyTorch 批量精确态矢实现执行，替代旧逐样本 PennyLane。线路、初始化、损失、优化器、训练子集和 checkpoint 规则不变，但不声称浮点权重逐位等于丢失的旧 checkpoint。',
           '- 原图、划分、标签和中心坐标沿用旧对齐数据。测试 1,500 个 9×9 patch，正类比例 20%。',
           '- Gaussian 噪声采用原代码的整图数组随机流：default_rng(37+int(σ×1000))，Iσ=clip(I+N(0,σ²),0,1)，随后重提取 patch 和特征；没有采用新版的共享标准正态场或五次噪声重复。',
           f"- 预设扫描强度：{protocol['sigmas']}。每点一次噪声实现，单次训练，不绘制标准差或置信区间。",
           '- 阈值候选为全部验证分数与 {0,0.5,1} 的并集，升序扫描、仅严格改进时更新，因此并列取最低阈值；测试全程固定。','',
           '## 三个存档参照点核对','',
           '| 模型 | σ | 旧 F1 | 本次 F1 | 本次−旧值 |','| --- | ---: | ---: | ---: | ---: |']
    for row in results['archive_anchor_comparison']:
        label=LABELS[MODELS.index(row['model'])]
        lines.append(f"| {label} | {row['sigma']:.2f} | {row['archived_f1']:.6f} | {row['reconstructed_f1']:.6f} | {row['f1_difference']:+.6f} |")
    lines += ['', '旧归档阈值未强行施加到新训练的 MLP，也没有按测试结果选择 sklearn 版本或训练轮数。上述差异意味着 MLP 不能与旧椒盐图拼成同一 checkpoint 的跨噪声结果。','',
              '## 本次完整 F1 曲线','',
              '| σ | 5D QNN | 5D MLP | 8D QNN | 8D MLP |','| ---: | ---: | ---: | ---: | ---: |']
    for sigma in protocol['sigmas']:
        values=[next(r['f1'] for r in results['rows'] if r['model']==m and r['sigma']==sigma) for m in MODELS]
        lines.append(f'| {sigma:.2f} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['','## 区间比较与解释','',
              'F1 保留率定义 R(σ)=F1(σ)/F1(0)。以下按 0–0.20 的 21 个实测点作梯形积分，再除以 0.20，得到区间平均值；不是 PR-AUC。','',
              '| 模型 | 平均绝对 F1 | 平均 F1 保留率 | 平均 AP |','| --- | ---: | ---: | ---: |']
    for model,label in zip(MODELS,LABELS):
        rows=[r for r in group(results,model) if r['sigma']<=.2]
        x=[r['sigma'] for r in rows]
        values=[np.trapezoid([r[k] for r in rows],x)/.2 for k in ('f1','f1_retention','pr_auc')]
        lines.append(f'| {label} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['',
              '保留率更高不必然意味着绝对 F1 更高；起始性能较低会影响保留率比较。正类占 20% 时全预测正类的 F1 为 1/3，强噪声下约 0.33 的平台不是良好区分能力的证据。'
              '结论仅适用于本旧协议单次运行，不能替代多种子、等训练样本量的稳健性验证，也不能概括为所有指标下的量子优势。','',
              '## 环境、核验与文件','',
              f"QNN 环境：Python {protocol['python']}，NumPy {protocol['numpy']}，Torch {protocol['torch']}；MLP 环境：{protocol['mlp_environment']}。",
              f"QNN 最优轮次：{[(r['model'],r['best_epoch']) for r in results['qnn_training']]}；MLP 实际训练迭代：{[(r['model'],r['iterations']) for r in results['mlp_training']]}。",
              f"4 个保存模型重放了所有 {audit['verified_rows']} 行测试指标对应的预测，最大预测差异为 0。MLP 阈值和 F1/AP 另与 sklearn 实现核对。",'',
              '- [F1 与保留率主图](qnn_5d8d_gaussian_legacy.png)',
              '- [单张 F1 图](qnn_5d8d_gaussian_legacy_f1.png)',
              '- [AP 对照图](qnn_5d8d_gaussian_legacy_ap.png)',
              '- 各图均有同名 SVG。', '',
              f"实验目录：`{directory.resolve()}`。协议、全部 F1/AP/precision/recall、存档核对、模型权重、归一化、逐样本预测、训练日志和加噪特征均保存于该目录。",'',
              '```powershell',
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/run_5d8d_gaussian_legacy.py --output-dir outputs/qnn_5d8d_gaussian_legacy_reproduction --mlp-python D:/anaconda/python.exe",
              "& 'D:\\anaconda\\envs\\qsnn\\python.exe' scripts/summarize_5d8d_gaussian_legacy.py --run-dir outputs/qnn_5d8d_gaussian_legacy_reproduction --outdir outputs/qnn_5d8d_gaussian_legacy_reproduction/figures",'```','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'outputs/qnn_5d8d_gaussian_legacy')
    parser.add_argument('--outdir',type=Path,default=ROOT/'docs')
    args=parser.parse_args()
    protocol,results,audit=(read(args.run_dir/name) for name in ('protocol.json','results.json','audit.json'))
    assert protocol['status']=='complete' and audit['status']=='passed'
    assert audit['results_sha256']==sha256(args.run_dir/'results.json') and audit['protocol_sha256']==sha256(args.run_dir/'protocol.json')
    for relpath,digest in protocol['source_sha256'].items():
        assert sha256(ROOT/relpath)==digest,relpath
    stems={'main':'qnn_5d8d_gaussian_legacy','f1':'qnn_5d8d_gaussian_legacy_f1','ap':'qnn_5d8d_gaussian_legacy_ap'}
    report_path=args.outdir/'qnn_5d8d_gaussian_legacy_report.md'
    targets=[args.outdir/f'{stem}.{ext}' for stem in stems.values() for ext in ('png','svg')]+[report_path]
    if any(p.exists() for p in targets):
        raise FileExistsError('Use a new output directory; do not overwrite figures silently')
    args.outdir.mkdir(parents=True,exist_ok=True)
    manifest={'results_sha256':sha256(args.run_dir/'results.json'),'generator_sha256':sha256(Path(__file__)),'figures':{}}
    for kind,stem in stems.items():
        fig,records=plot(results,kind)
        artifacts=[]
        for ext in ('png','svg'):
            path=args.outdir/f'{stem}.{ext}'
            fig.savefig(path,dpi=300,facecolor='white')
            artifacts.append({'path':str(path.resolve()),'sha256':sha256(path)})
            print(path)
        plt.close(fig)
        manifest['figures'][stem]={'series':records,'artifacts':artifacts}
    report_path.write_text(report(protocol,results,audit,args.run_dir),encoding='utf-8')
    manifest['report']={'path':str(report_path.resolve()),'sha256':sha256(report_path)}
    write(args.run_dir/'figure_manifest.json',manifest)
    print(report_path)


if __name__=='__main__':
    main()
