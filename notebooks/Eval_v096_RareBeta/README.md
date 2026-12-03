# LATENCE v096 · 全域与 Rare 主指标

Fig. 2 主表按方法依次报告 **全域 Macro-AP、全域 Macro-Fmax、Rare Macro-Fmax**。前两列衡量整个固定词表的排序和分类表现，第三列衡量模型检出低频功能的能力。每个可评 GO 权重相同，分数单位为 %，分数阈值 t 为 0–1。完整频次分层同时保留 Head、Med、Tail 的各项结果。Fig. 3 按训练支持 1–5 单列 few-shot。

## 在项目根目录运行

使用原服务器的 Python 3.10+ 环境和 NumPy ≥1.22。读取 COSMOS 及其配对测试还用到 pandas、SciPy、scikit-learn。解压评估包后即可运行，代码只读取现有预测与标签，每次创建独立的报告目录。

```bash
unzip -n LATENCE_v096_rare_beta_eval.zip
D=notebooks/Eval_v096_RareBeta
python -u "$D/evaluate.py" --task bp --methods LATENCE InterLabelGO ENGINE MZSGO
```

若已运行上一版 MacroPriority，直接用同一 run 里的 `Fig2_primary.tsv` 和 `fbeta_summary.tsv` 整理新表，原分数无需再读。下面的两个路径分别指向已完成的运行目录和一个新目录。

```bash
python "$D/focus.py" --run /path/to/macro_priority_v096/run_ID --out /path/to/new_focus_report
```

生成 `Fig2_headline.tsv` 和 `rare_beta_thresholds.tsv`。读取旧 COSMOS 运行时，将 `--run` 分别指向其 `all_candidates` 与 `exclude_direct` 子目录，并为两者各指定一个新输出目录。旧报告只有分层主表时可重排已知指标，其余格记为 NA。已完整扫描过的自定义 β 值按原记录转入。

用 `--task all` 运行 BP、MF、CC。默认输出到工程下 `outputs/latence_nbs_eval/rare_beta_v096/run_*`。数据盘改变时提供 `--data-root /path/to/latence-dataset`，报告另存可用 `--out /path/to/reports`。若已有上一版六指标的完整 run，可先复用逐 GO 表，随后按需要从分数重算阈值。

```bash
python "$D/reuse_run.py" --run /path/to/six_metrics_train_ia_v096/run_ID --out /path/to/new_regrouped_report
```

复用入口读取该次 `run.json`、`metrics.tsv` 和各域的 `per_go.tsv.gz`。它可恢复四分位分组 Macro-AP 和旧全域阈值处的逐组 Macro-F1。新的组内峰值或新 β 曲线需要原预测。直接读包内 `ready/` 即可查看历史结果；该目录无需单独安装或运行。

## 两幅图的频次分组

先在每个域的完整固定词表上，仅对训练支持数大于零的 GO 计算线性 Q25 和 Q75。每个 GO 在求分位点时计一次。边界同频者放入较低频桶，因此实际各桶术语数可能偏离 25%／50%／25%。所有方法共用边界。测试集仅决定某个 GO 是否可评。

| 域 | Tail / rare | Med / medium | Head / common |
|---|---:|---:|---:|
| BP | 1–3 | 4–37 | ≥38 |
| MF | 1–2 | 3–13 | ≥14 |
| CC | 1–3 | 4–34 | ≥35 |

全域两项主指标取自 `all`，候选词表包含训练支持为零的列。Rare 主指标的集合限定为训练支持大于零且不超过本域 Q25 的 GO。原报告的固定 `rare=1–9` 与本版 `rare` 有不同的分母。Fig. 3 的核心组 `few_1_5` 按绝对训练支持 1–5 取列；`few_6_9` 是相邻频次参照。同一 GO 可以同时出现在两张图中。在 BP，训练支持为 4、5 的 GO 属于 Fig. 2 的 Med，也属于 Fig. 3 的 few-shot。

主结果纳入组内测试阳性数 ≥1 的 GO。另在测试阳性 ≥3、≥5 时复算两项主指标，保留分母和每个筛选条件的全域阈值。BP Tail 三档分别有 219、14、5 个 GO，第一档含 171 个单例；CC Tail 在 ≥5 时没有可评 GO，输出 NA。这项敏感性分析同时改变了 GO 集合，不能充当置信区间。

## 如何读阈值与 β

* **Macro-AP** 对每个 GO 按原始分数给候选蛋白排序，并列分数一起纳入；计算非插值 AP，最后对合格 GO 取算术平均。每个小提琴观察值取逐 GO 的 `ap_pct`，粗线可取同组 `macro_ap_pct`。
* **Macro-Fmax** 在同一域、方法和组内用共同分数阈值 t。先对各 GO 求 F1，再对 GO 等权平均，最后在 t 上取最大值。同分峰取最小 t；沿用 v096 的 `score > t`，t = 0、0.001、…、1。没有调用的合格 GO 在该 t 贡献 0。
* **β 分析** 默认 β = 0.5、1、2，可通过 `--betas 0.5 1 2` 指定。β 控制精确率和召回率的侧重；t 控制预测调用。逐 GO 计算 (1+β²)TP / [(1+β²)TP+β²FN+FP]。保存各 β 的全曲线、对应组的最优 t、峰值处宏精确率／召回率、固定 t=0.5 处以及同一方法全域 F1 最优 t 处的表现。
* **各桶同阈值比较** 在 Fig. 2 看 `macro_f1_at_all_threshold_pct`，即在该方法、该域全词表选出的同一个 t 上比较 Tail、Med、Head。若比较过滤前后，`macro_fbeta_at_primary_all_f1_threshold_pct` 会把 t 锁定在测试阳性 ≥1 的全域 F1 峰。各组自己挑的 `threshold` 是描述性测试峰；若要估计实际部署阈值，应另用独立验证集选定后在测试集直接应用。

## Rare 的 β 与阈值怎么比较

在 `rare_beta_thresholds.tsv` 中，同一域、方法和候选协议各有 β=0.5、1、2 三行（自定义 β 时按实测输出）。`t_rare_beta` 在 Rare 内最大化逐 GO 的平均 Fβ。`t_all_beta` 在全域用同一个 β 选阈值。`t_all_f1` 固定在该方法全域 Macro-F1 的峰值，便于跨 β 比较同一批预测调用。

先读 `rare_macro_fbeta_at_t_all_f1_pct`，再对照 `rare_macro_fbeta_at_t_all_beta_pct` 与 `rare_macro_fbeta_max_pct`。`rare_peak_minus_at_t_all_beta_pp` 是全域阈值换为 Rare 专属阈值时的分数增量，单位为百分点。β=1 时 Rare 的组内峰精确对应第三项主指标。峰值时的宏精确率和宏召回率可解释变化来自哪一端。测试集峰值只用于描述比较；推广到新队列的操作阈值应由验证集选取。

## 输出

| 文件 | 读数 |
|---|---|
| `Fig2_headline.tsv` | Fig. 2 主表。每个候选协议、域、方法一行，前三项依次为 `macro_ap_pct`、`macro_fmax_pct`、`rare_macro_fmax_pct` |
| `rare_beta_thresholds.tsv` | Rare 各 β 的最佳阈值和分数、沿用全域阈值时的分数、峰值精确率与召回率 |
| `Fig2_primary.tsv` | 完整分层明细，保留上版文件名。四分位三组与 all 的Macro-AP、组内 Macro-Fmax、峰值 t、统一全域阈值处的组内 Macro-F1 |
| `Fig3_fewshot.tsv` | 训练支持 1–5 与 6–9，同样两项主指标 |
| `fbeta_summary.tsv`、`fbeta_thresholds.tsv.gz` | 摘要包含每一种 β × 测试支持门槛；完整 1,001 点曲线对应主分析（≥1） |
| `support_sensitivity.tsv`、`strata.tsv` | 每组有效 GO 数、单例数、阳性对数、阈值和分数，以及冻结分桶清单 |
| `per_go.tsv.gz` | GO ID、两种训练分组、测试支持、候选数、AP 及在各相应共同阈值下的 F1 |
| `status.tsv`、`run.json` | 输入缺件或不一致、运行状态、数据来源、边界及代码哈希。缺少任一方法时其他可算方法继续，报告落盘，退出码 2 |

主表以 `protocol,task,method` 标识一行，β 表另加 `beta`，分层明细另加 `group,min_test_positive`。重算主表与归档同名文件共用核心字段；归档另含逐指标来源列，`NA` 与实测 0 分开。

## 补充指标

`--supplementary` 增加 `supplementary_metrics.tsv`，含 Macro-AUROC、梯形积分的 Macro-AUPR、蛋白中心 wFmax 和 wAUPR。用同一域的固定训练 core 重新计算条件 IA，或通过 `--previous-six-run /path/to/run_ID` 复用已核验的同版本训练 IA。缺训练 IA 时仍保存两项排序补充及主评估，加权结果标记 NA。主运行无需 IA。AUROC 要求阳性、阴性同时存在；Macro-AUPR 的逐 GO PR 梯形面积与非插值 AP 可有明显差异，应在表注写明。训练 IA、加权网格和原版六指标定义见随包的冻结评估说明。

## 方法与输入

* LATENCE 读取冻结概率 NPY，全轴 BP/MF/CC 的 checkpoint step 为 9600/8160/4080。InterLabelGO 读取原 TSV；图表方法名使用 InterLabelGO。ENGINE 读取原 predictions pickle 并核对真值行。MZSGO 读取含 manifest、概率矩阵、支持掩码及双轴的 closed export。四者与同一固定 gold 对齐。数据迁移时可指定 `--reference-dir` 或 `--metadata-file`、`--latence-score bp=PATH`、`--interlabel-tsv bp=PATH`、`--engine-pkl bp=PATH`、`--mzsgo-export-dir PATH`。
* DeepGOZero、DeepGO-SE、DPFunc、ProGO-PSL 可用历史未截断的蛋白 × GO 原概率 NPY、行蛋白 ID 和列 GO ID 接入。先核对两轴集合，支持按 ID 重排。仅有部分 GO 的历史结果需要先核实缺失 GO 的原始输出约定；不同候选词表可另作覆盖分析。包内没有这四项全轴结果。
* COSMOS 使用独立配对入口。两种协议 `all_candidates` 与 `exclude_direct` 分别与同一批候选上的 LATENCE 比较，BP/MF/CC 对应的 LATENCE step 为 9600/9600/5040。各协议先沿用全域训练分位点，再选择可映射的蛋白与 GO。原始 COSMOS logits 用于 AP 排序，用 logit(t) 求调用；剔除直接上下文边时，两模型共用候选掩码。按协议单独呈现数值。原生输入为该域的 plan JSON、full TSV、冻结标签及对应 LATENCE 预测。可用 `--run-dir`、`--export-dir` 或 `--work-dir` 显式指定目录。COSMOS 入口加 `--supplementary` 可输出相同候选上的逐 GO AUROC 和梯形 AUPR。

```bash
python -u "$D/cosmos_priority.py" --task bp
python -u "$D/evaluate.py" --task bp --methods ProGO-PSL \
  --aligned-npy ProGO-PSL:bp=/path/to/scores.npy \
  --aligned-proteins ProGO-PSL:bp=/path/to/protein_ids.txt \
  --aligned-go ProGO-PSL:bp=/path/to/go_ids.txt
```

## 已有实测与回交

`ready/Fig2_primary.tsv` 里已有三个方法三个域的分桶 AP，以及四个方法的 all AP/Fmax。`ready/Fig3_fewshot.tsv` 已有四个方法三域的 1–5 AP/Fmax。MZSGO 在 Fig. 2 的新桶需要服务器上一版逐 GO 表或 closed export；四分位分组 Fmax 和完整 β 阈值曲线优先读取上版阈值摘要或从原分数计算。InterLabelGO 的个别 Rare 峰值可从固定词表的输出覆盖和历史分组峰精确恢复，见下段。原四方法 BP 六指标表与 v004 实验资料的哈希记录在 `ready/sources.json`。复用表不含基于合成样本的测量。

在 BP，Rare 的 219 个可评 GO 与 Fig. 3 的 1–5 组 356 个可评 GO，均只有 GO:0007415 收到 InterLabelGO 原 TSV 的预测。缺项在 v096 固定词表协议中计零；该 GO 在 t=0.012 首次达到 F1=1，其余 218 个在任意扫描阈值均为 0。因此三种 β 下 Rare 的峰都为 100/219=0.456621%，首次峰值 t=0.012。MF 的 82 个可评 Rare GO 都缺少调用，峰为零；CC 的 Rare 和 1–5 组有相同的三个受支持且有阳性的 GO，β=1 时可通过两个组的分母恢复峰值和 t。

这些归档推导值在 `ready/archived_fbeta_evidence.tsv` 中注明来源。主表优先采用实际阈值扫描；用于恢复旧报告的证据只在协议、指标和支持数匹配时生效。LATENCE、ENGINE、MZSGO 现有 BP 归档的 Rare Fmax 仍待上一版阈值摘要或实际分数。

首先回交 BP 运行目录中的 `Fig2_headline.tsv` 和 `rare_beta_thresholds.tsv`。如需同时核对小样本稳定性与数据来源，可附 `support_sensitivity.tsv` 和 `run.json`。缺件时另附 `status.tsv`。绘制阈值曲线或小提琴时分别使用 `fbeta_thresholds.tsv.gz` 和 `per_go.tsv.gz`。

COSMOS 的三域实测已从归档逐 GO AP 回收，在 `ready_cosmos/tables/{all_candidates,exclude_direct}/` 各有 Fig. 2、Fig. 3 和敏感性表。以 BP 为例，全部候选的 Tail 共 11 个可评 GO；屏蔽直接上下文边后剩 9 个。这两个协议在测试阳性 ≥3 时均无合格 Tail GO。该配对结果适合报告在特定候选上的表现；全词表对照仍从 `ready/` 或全轴服务器运行读取。

`ready/per_go_ap.tsv.gz` 已整理 22,005 行实测逐 GO AP，覆盖 LATENCE、InterLabelGO、ENGINE 三域。两套归档均可从包内证据独立重建：

```bash
python "$D/prepare_ready.py" --out rebuilt_full_fixed
python "$D/ready_cosmos/rebuild.py" --out rebuilt_cosmos
```
