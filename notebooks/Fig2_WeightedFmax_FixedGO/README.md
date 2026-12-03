# LATENCE v096 · IA 加权的蛋白中心 wFmax

在 Ind GO22 冻结独测上同时评估 LATENCE、InterLabelGO、ENGINE 和 MZSGO。主输出使用同一份 IA、同一组蛋白、同一 GO 轴、同一阈值网格，各方法分别选出自己达到最高 F 的阈值。运行只需 Python 3.10+、NumPy 和能读取原实验 pickle 的服务器环境。该目录可独立放进 `latence-project/notebooks/`。

## 直接重评

在服务器项目根目录执行。主结果建议先看 BP 的全部 GO。

```bash
unzip -n LATENCE_v096_weighted_Fmax.zip
python notebooks/Fig2_WeightedFmax_FixedGO/evaluate_wfmax.py --task bp
```

一次重评三域：

```bash
python notebooks/Fig2_WeightedFmax_FixedGO/evaluate_wfmax.py --task all
```

程序按历史路径查找归档分数。LATENCE 使用 BP 9600、MF 8160、CC 4080 的原始冻结概率。InterLabelGO 使用原始 pre-prop TSV，缺失配对补零。ENGINE 使用归档重训运行的预测和随附标签。MZSGO 使用完整 closed export，在固定 GO 轴上保留其缺项补零规则。四种预测经过与归档相同的 ID、输入哈希或导出清单核验。

路径迁移后可用以下选项（替换示例路径）。`--reference-dir` 可复用前一个绘图包中 `export_reference.py` 已导出的三域标签和轴。MZSGO 参数指向**包含** bp、mf、cc 子目录的父目录。

```bash
python notebooks/Fig2_WeightedFmax_FixedGO/evaluate_wfmax.py --task bp \
  --data-root /path/to/latence-dataset \
  --latence-score bp=/path/to/nbs_ind_test_prob.f32.npy \
  --interlabel-tsv bp=/path/to/original_preprop.tsv \
  --engine-pkl bp=/path/to/predictions_bp.pkl \
  --mzsgo-export-dir /path/to/mzsgo_v096_exports
```

若只完成部分方法，可用 `--methods LATENCE InterLabelGO` 等选择。新增模型可传 `--aligned-npy ProGO-PSL:bp=/path/to/scores.npy`、`--aligned-proteins ProGO-PSL:bp=/path/to/protein_ids.txt` 和 `--aligned-go ProGO-PSL:bp=/path/to/go_ids.txt`，并把该名加入 `--methods`。这个入口需要完整固定轴的概率矩阵和两条有序 ID 轴，按 ID 重排。对轴不全的历史方法需先查实覆盖及缺项策略。COSMOS 的官方 few-shot 协议使用单独的可选入口，见下文；独立四方法命令只计算 full_fixed。

## 定义与对照

给定一个 GO 频率组及共享阈值 t。对每个蛋白，在该组所有候选 GO 内用 IA 分别求预测、真值和二者交集的总权重。蛋白的加权精确率为交集权重 / 预测权重，加权召回率为交集权重 / 真值权重。跨蛋白分别平均后再取调和平均，扫描阈值求最大值及首次达到最大值的位置。每个阳性 GO 的权重按给定表查取，术语权重与训练支持数分箱独立。

- 默认 `--grid si100` 用 `score >= t`，t 为 0.01、0.02、…、1.00。发表版补充材料 §1A 给出比较符和阈值区间，100 个阈值是本次离散化选择，按原始分数数值与 float64 网格比较。`--grid cafa99` 完全照用 CAFA-evaluator 的 NumPy 网格（0.01 至 0.99，共 99 点，≥）。附加的 `--grid v096` 用旧评估器的 `score > t` 和 0.001 步长，含 0 与 1。每个口径各自输出独立运行记录。
- 分支全量评估中，纳入该域有原始阳性标签的测试蛋白。精确率取有正 IA 预测质量的蛋白平均，召回率取全部纳入蛋白平均，未调用者的召回贡献为零。原始真值均为零权重的蛋白仍占召回分母，该项贡献为零。零权重调用不构成有效覆盖。若整组无正权重真值，汇总为 NA。
- 分别评估全部、训练 core 支持数 1–5 和 6–9。分层时先限制候选列，再选出在该组至少有一个原始阳性的蛋白。因此分层 wFmax 是该子队列上的阈值描述量。全量包含两个低频组。原轴上没有测试阳性的候选 GO 仍能产生假阳性。各组同时输出各自最优阈值及该模型全量最优阈值下的分层 F，后者能显示重新调阈值的影响。
- 默认沿用导出时的概率和 `prop_annotations`。要检查统一层级传播后方法间的差距，可在另一运行加入 `--obo /path/to/frozen_go22.obo`。程序按同域 is_a/part_of 传播最大分数至祖先，含穿过轴外节点的路径，并检查固定真值是否已满足同一关系的祖先闭包。必须采用与冻结标签和轴匹配的 OBO。缺本体、别名冲突或真值不闭合时保留诊断。发表结果还依赖作者的队列、权重表和复合模型，当前运行回答的是 LATENCE 队列上的比较。

## 权重及审计

默认使用随包的 `resources/CAFA5_IA.txt`。该表是独立的公共 CAFA5 参考，与 MZSGO 作者固定版本中的文件逐字节一致。未核实它与 InterLabelGO+ 论文实验或 LATENCE 2022 训练语料的 IA 相同。若要严格限定为 2022 训练时点的权重，需使用有该时点训练记录和本体依据的 IA。如有这份权重，传 `--ia /path/to/GO22_training_IA.tsv` 重新比较四个方法，记录文件哈希。文件为两列 GO ID 和非负权重，无表头。请保留 IA 来源、时间与构造规则，测试标签仅供评分。

默认 `--missing-ia report` 在权重求和时忽略缺 IA 的项，仍沿用原始标签判定蛋白队列。审计表逐 GO 区分“无 IA 记录”“显式 IA=0”和“IA>0”。若要求冻结词表每列都能映射，可用 `--missing-ia error`。包内已有三域按组的真实映射统计 `resources/ia_coverage_v096.tsv`，该表不含模型性能。

## 结果文件

默认写入 `outputs/latence_nbs_eval/wfmax_v096/run_*/`，每次运行创建新目录。

| 文件 | 用途 |
|---|---|
| `wfmax.tsv` | 各方法、频率组的 wFmax、峰值加权 P/R、最佳阈值、预测覆盖和有效蛋白数。分数为 0–100，阈值和覆盖率为 0–1 |
| `latence_deltas.tsv` | 相同运行内 LATENCE 减各外部方法的百分点差，仅在双方结果可用时计算 |
| `<域>/threshold_curves.tsv` | 每个阈值的加权 P/R/F 和覆盖数，可以直接回交绘图或复核峰值 |
| `<域>/ia_axis.tsv` | 当前权重文件对冻结 GO 轴的逐列映射和训练、测试支持 |
| `status.tsv`、`run.json` | 实际进入计算的模型文件、配置、哈希和缺件。部分缺件时保存其它可用结果，退出码 2 |

两个低频组仍以原逐 GO 等权 Macro-AP 为主。wFmax 高说明在相应候选、IA 和蛋白队列内，存在一个共享阈值能够更好地兼顾信息加权的精确率与召回率。单一测试集峰值用于描述模型，不能直接当作部署阈值。比较时一并查看最佳阈值处的 P、R 和覆盖率。

## 给原四个评估脚本增加可选参数

独立重评入口即可完成全部四方法比较。若要让原有评估命令顺带产出 wFmax，包内也有基于已核验源版本的四文件补丁。在已有这四份原脚本的项目根目录执行一次：

```bash
git apply --check notebooks/Fig2_WeightedFmax_FixedGO/legacy_entrypoints.patch
git apply notebooks/Fig2_WeightedFmax_FixedGO/legacy_entrypoints.patch
```

原命令附加 `--wfmax-ia notebooks/Fig2_WeightedFmax_FixedGO/resources/CAFA5_IA.txt` 即可，支持可选 `--wfmax-dir`。这个入口直接接收原脚本校验后的内存矩阵，按 `si100` 和原始分数运行。旧评估脚本本身仍按原行为更新其输出目录；如需保留旧结果可使用其原有 `--output-dir` 指向新目录。进行 LATENCE 旧入口重评时显式选定 step，如仅 BP 使用 `--step bp=9600`。补丁对应 `reevaluate_latence_v096.py`、`evaluate_interlabel_v096.py`、`evaluate_engine_v096.py` 和 `evaluate_mzsgo_v096.py`；服务器有本地改动时请根据 diff 合并，或直接使用本包独立入口。

## COSMOS 独立 few-shot 协议

若已运行原 `notebooks/export_cosmos_fewshot_v096.py evaluate`，可使用另一份可选补丁，在相同输入和已核验的原分数上增加 wFmax。保留原 evaluate 命令中的 `--run-dir`、`--metadata-file`、`--project-root` 等实参，加入 `--wfmax-ia notebooks/Fig2_WeightedFmax_FixedGO/resources/CAFA5_IA.txt` 并用 `--output-dir` 指向新的评估目录。按原归档对照固定 LATENCE step，BP/MF/CC 分别为 9600、9600、5040。

```bash
git apply --check notebooks/Fig2_WeightedFmax_FixedGO/cosmos_entrypoint.patch
git apply notebooks/Fig2_WeightedFmax_FixedGO/cosmos_entrypoint.patch
```

对应输出在该报告的 `weighted_fmax/` 中。两种模型使用相同的候选矩形；exclude_direct 同时从双方的分子、分母与候选中剔除直接上下文边。COSMOS 使用原始有限 logits 与概率阈值的 logit 比较，LATENCE 使用原生概率。该入口需要已有每域的 `<task>_plan.json`、`<task>_full.tsv` 及原 evaluate 依赖的标签、轴、频数与 LATENCE 导出。之前的聚合 few-shot 表只能复核口径。

## 复核与资料

```bash
python -B notebooks/Fig2_WeightedFmax_FixedGO/test_weighted_metric.py
```

实现使用按蛋白分桶的阈值累计。用官方 CAFA-evaluator 提交 `d09ba823b15d4e8a57cd1311c73e5fec3ef1c035` 的混淆矩阵与归一化函数进行同轴、同阈值核对。固定样例 99 个阈值的 P、R、F 和覆盖数逐点相同，10 个随机样例的最大绝对差为 2.22×10⁻¹⁶。这个核验覆盖指标内核。真实 Ind GO22 评分需要完整标签和预测。包内的已知测试标签列计数、旧 Fmax、逐 GO AP 或日志均值无法反算 wFmax。

- InterLabelGO+ 发表论文与 SI §1A/S1–S3。[主文](https://doi.org/10.1093/bioinformatics/btae655) · [补充材料，第 1 页](https://pmc-oa-opendata.s3.amazonaws.com/PMC11568131.1/btae655_supplementary_data.pdf)
- CAFA-evaluator 的默认蛋白归一化、IA 文件格式与层级传播选择。[官方实现](https://github.com/BioComputingUP/CAFA-evaluator)
- InterLabelGO 仓库的 FmaxMetric 是训练监控函数，其精确率、召回率都使用 coverage 归一。本次独测采用发表版 S2/S3 的分母设计。[作者代码](https://github.com/QuanEvans/InterLabelGO/blob/main/Network/model_utils.py)
- 随包 IA 原始文件署名：A S Harshavardhana，2024，*CAFA PROTEIN DATASET*，Zenodo v1，源自 Kaggle CAFA5，原文件未修改。MD5 `0f9abca5bd75581dbcb570c6171675da`。SHA-256 `9612326576384847c02ab08a5e9ea0558766a6ce3ec076a1664f975344cf498f`。[数据与许可](https://doi.org/10.5281/zenodo.10951709) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
