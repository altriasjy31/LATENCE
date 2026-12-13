# Fig. 2 · 恢复完整 v096 独测集

三张图采用原始 `ind_test / full_fixed / prop_annotations`。MF、BP、CC 的全域可评 GO 数为 1,285、5,303、747。LATENCE 使用原图中的 step 8160、9600、4080。四个已有方法的汇总值、逐 GO AP 和阈值曲线优先复用此前核验的全域结果。之前的 COSMOS 候选五法图对应受限子集，指标分母与原 Fig. 2 不同。

COSMOS 在全域版采用覆盖感知评价。按原图谱映射可用的原始 logits 排序，未能映射的蛋白–GO 配对及有直接上下文边的配对以零分弃权。相关测试阳性仍纳入原分母。Macro-AP 的曲线积分计入最后一个并列的弃权分数段，沿用 v096 AP 的并列分数处理。Macro-F1 采用 β=1 和 `score > t`，因此弃权配对不产生预测调用。

## 已经核验的图和数据

| 文件 | 内容 |
|---|---|
| `preview/Fig2_full_fixed_headline_mf_bp_cc.*` | 重绘后的三域汇总图，包含五法 Macro-AP 和 Rare Macro-AP。COSMOS 的 Macro-Fmax 留待完整阈值扫描 |
| `preview/Fig2_full_fixed_perGO_AP_rare_mf_bp_cc.*` | 三域五法 Rare 逐 GO AP 分布 |
| `preview/Fig2_full_fixed_perGO_AP_all_bp.*` | BP 五法全域逐 GO AP 分布 |
| `preview/Fig2_full_fixed_MacroF1_threshold_mf_bp_cc_four_verified.*` | 恢复的原四法三域 F1 阈值图，星旁标峰值 |
| `data/BP_MacroAP_protocol_audit.tsv` | BP 的 GO 范围和蛋白范围对原两方法差异的影响 |
| `data/COSMOS_full_AP_headline.tsv`、`data/COSMOS_coverage.tsv` | COSMOS 全域 AP、各域覆盖率的分子分母，以及可核验的 F1 在 t=0 处的单点 |

包内的 COSMOS 全域 AP 从已核验的映射候选逐 GO AP、覆盖范围内阳性数和完整真值支持数精确重建。对任意有阳性的 GO，若 P 是完整独测阳性数，M 是有分数的阳性数，N 是完整测试蛋白数，则全域 AP 等于 `(M/P) * AP_mapped + ((P-M)/P) * (P/N)`，其中公式中的 AP 是 0 到 1 的比例。阈值曲线需要逐配对分数，现有峰值和逐 GO AP 表提供的 `t=0` 点不能确定曲线的其余位置或 Macro-Fmax。

## 服务器补齐实测图

在 `latence-project` 根目录执行。需要 Python 3.10+、NumPy、Pandas、SciPy、scikit-learn 和 Matplotlib 3.6+。

```bash
unzip -o LATENCE_v096_Fig2_FullFixed_COSMOS.zip
D=notebooks/Fig2_FullFixed_COSMOS
python -u "$D/evaluate_cosmos.py"
python -u "$D/plot_fig2.py"
```

`evaluate_cosmos.py` 复用已有的 `<task>_plan.json` 和 `<task>_full.tsv`，扫描全轴 COSMOS 的 1,001 个阈值，无需重新推理。自动查找工程和数据盘的 `outputs/latence_nbs_eval`。有多个打分目录时可传 `--cosmos-run bp=/path/to/run` 等参数。也需要原独测元数据和冻结的蛋白、GO 轴。轴迁移时可用 `--mzsgo-export-dir` 指定包含各域轴清单的父目录。输出在 `outputs/fig2_cosmos_full_fixed_data`。

`plot_fig2.py` 自动复用原 RareBeta 全域报告。在本地缺失的部分是 MF/CC 的 MZSGO 全域逐 GO AP 和原四方法完整阈值表。可通过 `--baseline-run mf=/path/to/original_run` 或 `--baseline-run cc=/path/to/original_run` 显式指定。其中 MF 的已知报告目录为 `run_20261203T061248Z_0c0dceaa`，CC 为 `run_20261203T061605Z_11bf00c1`。绘图前自动检查原检查点、全域与 Rare 分母，并与原四法汇总值核对。输出在 `outputs/fig2_full_fixed_restored`，每图包含 SVG、PDF、PNG。

用 `--distribution rare` 可画三域 Rare 小提琴。用 `--tasks bp` 可以先补齐和检查 BP。汇总表中的待评项目以 NA 显示。现有三域四法阈值图可直接使用，待服务器扫描后合入实际 COSMOS 曲线。
