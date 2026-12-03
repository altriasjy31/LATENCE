> 历史评估说明。本文命令中的 `src/`、`data/` 以本目录为基准，当前图组的运行入口及输出位置见 [Fig2a_README.md](../Fig2a_README.md)。

# LATENCE v096 多方法 Fig. 2a 绘图包

现有结果已放在 `data/`，四张实测图及对应的绘图摘要在 `figures/`。先打开 `figures/full_fixed_rare_le5.svg` 可看低频功能主比较。新方法按相同字段导入后即可重新出图。包内的 `src/` 都是可编辑的 Python 源文件。

## 直接绘图

在解压后的 `latence_fig2a_methods` 目录运行。建议 Python 3.10+。

```bash
python -m pip install -r requirements.txt
python src/plot_fig2a.py --protocol full_fixed --group all
python src/plot_fig2a.py --protocol full_fixed --group rare_le5
python src/plot_fig2a.py --protocol cosmos_fewshot_all_candidates --group all
python src/plot_fig2a.py --protocol cosmos_fewshot_exclude_direct --group all
```

每条命令生成 SVG、PDF、PNG 和同名 TSV。SVG 保留文字，适合导入 PPT。TSV 记录每个分支、方法、均值、中位数、分母，以及有无逐 GO 样本。`--formats svg pdf` 可指定导出格式，`--out` 可指定图稿目录。图宽固定，增添方法时按实际方法数增加图高。配色与显示名称在 `src/plot_fig2a.py` 开头。

## 方法与比较口径

| 比较 | 当前材料 | 画法 |
|---|---|---|
| Ind GO22，全固定词表 | LATENCE v096、InterLabelGO pre-prop、ENGINE 均有 MF、BP、CC 的逐 GO AP | 三列并列，每个小提琴由同一方法、同一域、同一组的逐 GO AP 构成 |
| 同一 Ind GO22 | MZSGO 有三域全量和 1–5 组的服务器日志均值 | 空心菱形展示日志均值。补齐逐 GO 后，使用同一方法名重画可得到小提琴和中位数，脚本核对本次所画组的均值 |
| COSMOS 官方 few-shot 可映射候选 | COSMOS 和 LATENCE 在同一协议下有配对逐 GO AP | 两张配对图分别对应全部映射候选和剔除直接上下文边的候选。两种协议各自重算阳性分母 |
| 历史预测待接入 | DeepGOZero、DeepGO-SE、DPFunc、ProGO-PSL | 可从 NPY 接入固定词表主比较。核对一域即可先画一域，另两域显示 No result |

主比较沿用 v096 的 `ind_test / full_fixed / prop_annotations`。MF、BP、CC 的 LATENCE step 分别为 8160、9600、4080。few-shot 则分别为 9600、9600、5040。COSMOS 配对仅在其可映射候选内评估，直接上下文边的排除同时应用于两种方法。它在两个协议中分别有 197/1177/133 和 194/1171/129 个可评 GO（MF/BP/CC）。Ind GO22 是本项目沿用的视图名，精确本体日期需以归档文件核实。

`all` 含有测试阳性的所有 GO。`rare_le5` 由冻结训练 core 支持数 1–5 界定，另要求测试阳性数大于零。逐 GO 按蛋白分数计算非插值 AP，同分一起计入，然后对可评 GO 取等权均值。主比较的低频组分别含 MF 194、BP 356、CC 39 个 GO。导出及绘图均用 0–100。填充轮廓表示逐 GO 的平滑分布，宽度分别归一化，轮廓截在该组实际观测区间。实心菱形取逐 GO 等权均值，短线取中位数。二者均由原始逐 GO 值计算。单一观测值或常数分布仅显示统计标记。

**结果解释**  归档的 ENGINE 是本次重训运行的 sigmoid 预测，已核验蛋白和金标准对齐，训练切分仍待核实。InterLabelGO 使用 pre-prop 导出和原约定的缺失配对补零策略。它在全固定词表上的 Macro-AP 同时受输出覆盖影响。MZSGO 的 MF 低频专项审计发现部分训练与测试记录同序列且同 GO，结果限于所审计子集。MZSGO 的复核和正式出图可补服务器原指标与逐 GO 表。COSMOS 的少数原始 AP 因浮点尾差略高于 100，取数时将小于 3×10⁻¹⁴ 个百分点的越界截回 100。

## 接入下一份预测 NPY

先核原方法的预测导出程序或清单，确认文件对应哪个 checkpoint、测试切分、GO 版本、输出阶段及分数类型。每份预测需要配套的有序蛋白 ID 和有序 GO ID，或能从原程序和数据还原这两个顺序。若有同次导出的标签矩阵，可一并核验。仅凭矩阵形状无法识别行列顺序。

**一、一次性导出冻结参考。** 在可访问原 v096 独测数据的服务器上，从本包运行以下命令。将示例中的 ZIP 路径改为原代码交接包的位置。若数据目录迁移，可加 `--data-root /实际路径/latence-dataset`。

```bash
python src/export_reference.py \
  --handoff-zip '/path/to/LATENCE_Code_Experiments_Handoff_v004(1).zip' \
  --task all --output-dir reference
```

该命令复用原解码程序并按归档 SHA-256 核验标签、蛋白轴、GO registry、词表及逐 GO 阳性数。每域生成 `reference/<task>/labels.npy`、`protein_ids.txt`、`go_ids.txt` 和 `manifest.json`。真实标签需要服务器上的 `unidata_with_exp_train_pseudo.pkl`、各域的 `protein_ids.txt`、`go_registry.tsv` 和 `go_terms_<task>.txt`。本包已附作图表，可以在无这些服务器输入的环境直接复画前述四张图。

**二、导入一个方法的一个分支。** 以 DeepGOZero 的 BP 为例。将预测文件及轴路径改为旧结果的实际位置，`--source-run` 填原运行名、检查点及输出阶段。其余方法可依次使用方法名 `DeepGO-SE`、`DPFunc`、`ProGO-PSL`。

```bash
python src/import_npy.py \
  --task bp --method DeepGOZero --scores /old_run/bp/scores.npy \
  --protein-ids /old_run/bp/protein_ids.txt --go-ids /old_run/bp/go_ids.txt \
  --reference-dir reference/bp --reference-go-table data/reference_go.tsv.gz \
  --score-kind probability --source-run 'original-run-and-output-stage' \
  --out-dir imports/DeepGOZero/bp
```

- 默认矩阵布局为蛋白 × GO，转置导出可加 `--score-layout go-protein`。标识轴支持逐行文本、一维字符串 NPY，以及通过 `--protein-column`、`--go-column` 指定列名的 TSV。有旧标签时加 `--prediction-labels /old_run/bp/labels.npy`。
- `--score-kind` 可取 `probability`、`logit`、`ranking`。分数越高表示越可能为阳性。原分数保留并列和原精度。使用仅存的 top-K 截断分数时，应先查明未输出配对的含义和填充规则。
- 完整蛋白成员必须吻合，顺序按 ID 重排。GO 列缺失或多出时默认报错。确认确为模型原生词表缺项且比较协议规定给零概率时，可显式加 `--missing-go zero`。只有原轴外 GO 经审计后方使用 `--extra-go drop`。全列同分时该 GO 的 AP 等于其测试阳性比例。
- 蛋白集合、注释快照或候选协议不同的旧运行需要先报告差异。相应结果可单列为历史比较，或在原方法确能重评分时仅补这一项。模型权重仅在旧分数无法覆盖所需实验且需要推理时使用。
- 导入成功会写出 `per_go.tsv`、`summary.tsv` 和 `provenance.json`，其中保留训练支持、预测覆盖、分组、输入哈希和缺失 GO。新导入使用新输出目录，重复版本通过 `--extra-per-go` 明确选择。训练时期的数据库版本、模型训练/测试重叠需结合原实验记录另行核验。

**三、重画。** 扫描导入目录后，已完成的分支自动加入图中。每个方法每域保留一份活动结果。

```bash
python src/plot_fig2a.py --protocol full_fixed --group rare_le5 --imports imports --out figures_updated
python src/plot_fig2a.py --protocol full_fixed --group all --imports imports --out figures_updated
```

已有按原协议评估的逐 GO TSV 时，可跳过 NPY 评估，直接指定 `--extra-per-go /path/to/normalized.tsv`，可重复传入。统一列为 `protocol, task, method, go_id, train_core_count, test_positive_count, ap_pct`。TSV 仅保留有测试阳性的 GO。`protocol` 取 `full_fixed`。`task` 为小写 `mf/bp/cc`。需从原评估记录确认相同的独测蛋白、金标准与候选。绘图入口再核对可评 GO 集合及逐 GO 训练、阳性计数。MZSGO 原报告可按此方式补回分布，使用方法名 `MZSGO`。同一方法、分支和协议若有两份逐 GO 表，脚本会报出重复。

## 来源与复核

`src/prepare_handoff.py` 从原交接包中的两个 evidence ZIP 及 `results/` 还原数据。原始成员名、指标状态、模型 step 和对照 step 均在预处理输出中保留。

```bash
python src/prepare_handoff.py --handoff '/path/to/LATENCE_Code_Experiments_Handoff_v004(1).zip' --out data_rebuilt
```

`data/per_go.tsv.gz` 有 28,007 条实测方法–GO 记录，`data/summary.tsv` 有 48 条分组摘要，`data/reference_go.tsv.gz` 有 31,253 个固定 GO 列，含无测试阳性的列。全部 42 条有逐 GO 输出的摘要均核对了 Macro-AP、可评 GO、阳性配对数和候选配对数。另 6 条来自 MZSGO 日志，已核对分母。历史 NPY 读取、错序重排、同分 AP、转置、显式缺列策略和标签冲突检查使用了合成数据测试。四种待接入方法的真实 NPY 尚待提供。
