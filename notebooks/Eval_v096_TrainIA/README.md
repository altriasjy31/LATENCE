# LATENCE v096 · 用训练集 IA 重评六项指标

在服务器项目根目录运行。此目录包含评估所需的代码与冻结输入契约，首次安装只需本 ZIP。沿用原实验 Python 3.10+ 环境，以便 NumPy 和原 pickle 所需的库版本兼容。独立 COSMOS 入口另用 pandas、SciPy、scikit-learn。

## BP 四方法

```bash
unzip -n LATENCE_v096_trainIA_six_metrics.zip
D=notebooks/Eval_v096_TrainIA
python -u "$D/evaluate.py" --task bp --methods LATENCE InterLabelGO ENGINE MZSGO
```

一次运行先拟合 BP 训练 IA，再在同一份冻结测试标签及相应方法的原分数上计算六项指标。每个分支拟合一次，四方法共用所得权重。缺件时控制台和 `status.tsv` 标明实际查找路径和受影响的步骤。改用 `--task all` 可分别拟合 BP、MF、CC。每次写入一个新的 `outputs/latence_nbs_eval/six_metrics_train_ia_v096/run_*`，终端最后一行打印绝对路径；可用 `--out` 指定输出父目录。

默认从数据盘和项目的 `outputs/latence_nbs_eval/wfmax_v096/run_20261202T084855Z_0137a29d` 查找你反馈的旧报告。它含 `run.json` 和 `wfmax.tsv` 时，读取 IA 文件标识和 SHA-256、网格、比较符、传播与缺失值设置；迁移后可传 `--previous-run /path/to/old_run`。只有控制台记录时，读取包内 12 个原始 BP 数值，比较行明确标注旧设置未核实。日志中“原始 TSV GO=4871，与固定词表交集=4868”对应 InterLabelGO 原预测表的 GO 覆盖；固定轴比较仍使用全域词表和冻结的未输出配对规则。

## 报告怎么读

| 文件 | 用途 |
|---|---|
| `metrics.tsv` | 每个域 × 方法 × 训练支持组一行。前六个指标按 Macro-AP、Macro-AUROC、Macro-AUPR、Macro-Fmax、wFmax、wAUPR 排列，单位统一为 %。分组为全部、1–5、6–9，全部包含两个低频组 |
| `<域>/train_ia/ia.tsv`、`ia_audit.tsv`、`manifest.json` | 拟合得到的 IA（bit），每个 GO 的父项交集支持、闭包后训练支持、映射状态与训练来源 |
| `<域>/ia_axis.tsv` | 映射到独测固定轴的 IA，区分显式零权重和缺失，附训练及测试支持数 |
| `<域>/per_go.tsv.gz` | GO × 方法的 AP、AUROC、梯形 PR-AUC、全轴最优阈值下的 F1，以及所属低频组最优阈值下的 F1。不属于两个低频组的 GO，其分组 F1 记为 NA |
| `<域>/weighted_pr.tsv` | 每组、每个阈值的加权 P/R/F、覆盖和是否用于 wAUPR，可复核两项蛋白中心指标 |
| `previous_wfmax.tsv` | 同时提供旧/新 wFmax、旧/新 wAUPR 及各自的百分点差。旧 wAUPR 由旧 run 的 <域>/threshold_curves.tsv 按新积分约定复算；缺曲线或曲线与旧峰值不符时该项记 NA。查看 `comparison_status`、旧/新 IA 哈希和旧曲线来源，再解释差值 |
| `archive_checks.tsv` | 新算的 Macro-AP 和 Macro-Fmax 与可用归档的比对，包括服务器日志转录的 MZSGO |
| `status.tsv`、`run.json` | IA、分数、参考标签的状态、数据与代码哈希、指标口径和实际使用的文件 |

正常运行无需训练、推理或 GPU。缺 IA 时，测试参考和原分数可用的方法仍计算其四项宏指标，加权两列填 NA。已知方法仅缺少原分数或整份标签时，可从冻结档案回填已有 AP、Fmax，并在 `macro_origin` 标为 `archive_only:...`。读取到哈希冲突或标签不匹配的分数时单独标错。缺少任一核心输入的独测运行保存当前报告并以退出码 2 提示。合格分母存在但全未命中可得到真正的 0；整组没有正 IA 真值时加权分数为 NA。

## 六个指标的定义

| 指标字段 | 当前协议 |
|---|---|
| `macro_ap_pct` | 单个 GO 在全体候选蛋白上的非插值 AP，同分同入，然后对有测试阳性的 GO 等权平均。低频主指标 |
| `macro_auroc_pct` | 各 GO 的 ROC 曲线面积等权平均。GO 需同时有基准阳性和阴性，正负同分计半 |
| `macro_aupr_pct` | 对每个有测试阳性的 GO，在不同原始分数处取 PR 点，包含空调用端点 (R=0,P=1)，对召回轴做梯形积分，再平均各 GO 面积。等价于逐列 `auc(recall, precision)` 配 `precision_recall_curve` |
| `macro_fmax_pct` | 先在同一阈值下平均各有测试阳性 GO 的 F1，再取最大值。沿用 v096 的 `score > t`，0…1、步长 0.001，首次并列峰值胜出 |
| `wfmax_pct` | 按 GO 的训练 IA 对每个蛋白的命中、预测和真值质量求和。加权精确率在有正 IA 调用的合格蛋白中平均，召回率在该组所有有原始阳性的蛋白中平均，随后求调和平均并取阈值峰值 |
| `waupr_pct` | 对同一条蛋白中心加权 PR 曲线施行梯形积分。由高到低扫描阈值，从单个空调用端点 (R=0,P=1) 起步，纳入全部有正 IA 调用的阈值，保留真实零命中点与重复召回的先后次序，到最低阈值实际达到的召回为止。剩余召回区间不外推 |

Macro-AP 与 Macro-AUPR 对并列、离散分数特别敏感。一列 GO 若只有 1% 阳性且全部预测同分，AP 是 1%，按上述梯形定义的 PR-AUC 为 50.5%。应同时查看逐 GO 的排序和分数并列情况。两个面积不能作为两份独立的性能证据。

wFmax 与 wAUPR 复用同一条曲线。默认跟随可验证旧报告的加权阈值网格；无旧报告时用 `si100`（0.01, 0.02, …, 1.00，`score >= t`）。`--weighted-grid cafa99` 采用 CAFA-evaluator 原浮点网格；`--weighted-grid v096` 采用严格大于的 1,001 点网格。AUWPR 在 InterLabelGO+ 补充材料 §1 定义为不同阈值的加权 PR 曲线面积，其中未规定积分法、网格步长和端点。本项目的梯形与端点约定写入报告，因此可用“wAUPR，protein-centric, IA-weighted, grid-based”表述。比较不同网格时同时看 `waupr_max_observed_wrecall_pct`。所有 Fmax 的测试峰值按描述性指标使用。

## 训练 IA 的统计对象和输入

仅用该域冻结训练 core 蛋白的 gold。先按历史 OBO 的同域 is_a/part_of 传播注释，再按蛋白去重。对于术语 g，令 n 为标注 g 的训练蛋白数，d 为**同时**标注 g 所有直接父项的训练蛋白数，计算 IA(g) = log2[(d+1)/(n+1)]。分支根置零。没有训练蛋白满足父项组合时，先验平滑给零并在审计表标出。无法映射的术语独立登记。默认缺失 IA 对质量贡献为零，采用 `--missing-ia error` 可要求全轴均有可用 IA。每个方法使用同一个分支权重文件。训练支持分箱沿用原冻结支持；各方法使用同一测试 GO 可评规则。

原训练 ID、验证及 weak ID、gold CSR、蛋白与 GO 注册表及逐 GO core_counts 从冻结 `unified_dataset_manifest.json` 核对。BP 的相对位置为 `outputs/latence_nbs_experiments/v094/backbone_hard_modelout_soft/`，MF 与 CC 分别为 `v096/mf_dataset/` 和 `v096/cc_dataset/`。支持在数据盘或工程盘查找。若 CSR 已迁移或缺失，可从同次归档的原始 gold 边恢复，重建文件需通过原哈希核验。历史 OBO 可由 GO 注册表旁的 `gg_relations_manifest.json` 定位和校验。

```bash
python "$D/evaluate.py" --task bp \
  --data-root /path/to/latence-dataset \
  --ia-manifest bp=/path/to/unified_dataset_manifest.json \
  --ia-obo /path/to/historical.obo
```

`--ia-obo` 只控制权重拟合。所用训练 gold 是固定词表的投影；其他历史标签可以改变某些父项分母。要计算更完整语料上的 IA，可以用 `--extra-train-annotations bp=/path/to/annotations.tsv` 补充同一历史时点、同域、同一批训练 core 蛋白的 `protein_id`、`go_id` 两列记录（表头加制表符）。测试标签不参与 IA 拟合。宏指标沿用方法原分数。加权指标如需统一传播分数，另用 `--weighted-score-obo /path/to/historical.obo` 并核对旧报告是否也有该步骤。

## 预测输入与方法覆盖

LATENCE 从冻结概率 NPY 读取，BP/MF/CC 的步数为 9600/8160/4080；InterLabelGO 从原始 pre-prop TSV 读取且对未报配对按原协议补零；ENGINE 从含真值的归档 pickle 读取并按蛋白核对；MZSGO 从完整 closed export 读取并核对未支持 GO 的原输出约定。支持旧参数 `--latence-score bp=PATH`、`--engine-pkl bp=PATH`、`--interlabel-tsv bp=PATH` 和 `--mzsgo-export-dir PATH`。测试标签从 `unidata_with_exp_train_pseudo.pkl` 或 `--reference-dir` 指定的冻结标签缓存读取。

DeepGOZero、DeepGO-SE、DPFunc、ProGO-PSL 可以接入完整的独测蛋白 × GO 原概率矩阵，配套有序的两条 ID 轴，按 ID 重排。只包含特定 GO、Top-K 导出或只有二值调用的历史文件须先核实覆盖与原始分数。以下为 BP 的命令。

```bash
python "$D/evaluate.py" --task bp --methods ProGO-PSL \
  --aligned-npy ProGO-PSL:bp=/path/to/scores.npy \
  --aligned-proteins ProGO-PSL:bp=/path/to/protein_ids.txt \
  --aligned-go ProGO-PSL:bp=/path/to/go_ids.txt
```

COSMOS 在自身 few-shot 图的可映射候选上做配对比较。相同训练 IA 拟合规则应用于 LATENCE 与 COSMOS，再分别按全部候选、去除直接上下文边的两种协议输出六指标。运行 `python "$D/cosmos/evaluate.py" --task bp`。需该域已有的 `bp_plan.json`、`bp_full.tsv`（逐配对 logit 与直接边标记）、冻结标签与轴文件，以及 LATENCE 对应检查点的原生预测；可用 `--run-dir` 显式选择这次导出。该协议固定 SI100 加权网格，配对 LATENCE 的 BP/MF/CC 步数为 9600/9600/5040，结果写入单独目录。

[InterLabelGO+ 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11568131/) · [补充材料 §1](https://pmc-oa-opendata.s3.amazonaws.com/PMC11568131.1/btae655_supplementary_data.pdf) · [作者 IA 实现](https://github.com/QuanEvans/InterLabelGO/blob/39c901351cf8c53119ef3df9156c2686eb52d1ab/utils/ia.py) · [scikit-learn 的 AP 定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
