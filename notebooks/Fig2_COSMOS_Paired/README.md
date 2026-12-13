# COSMOS 与 LATENCE 配对评估

`data/COSMOS_paired_metrics.tsv` 汇总了三域已有实测的 Macro-AP、Macro-Fmax（β=1）和 Rare Macro-AP。各方法共用官方 few-shot 图上可映射的蛋白和 GO 候选。两种掩码分别保留全部映射候选，及从两种方法中同时排除已有直接上下文边的配对。Rare 按该域冻结训练频次的 Q25 定义。排除直接边后，Rare 的可评 GO 数在 MF、BP、CC 分别为 2、9、2。

三域配对表所用的 LATENCE step 为 MF 9600、BP 9600、CC 5040。绘图标题和输入记录会标明掩码。配对曲线使用单独的候选分母，结果对应这一候选子集。

## 复用已完成的评估曲线

在 `latence-project` 根目录执行：

```bash
unzip -o LATENCE_v096_Fig2_COSMOS_Paired.zip
D=notebooks/Fig2_COSMOS_Paired
python -u "$D/plot_cosmos_f1.py" --out outputs/fig2_cosmos_paired
```

默认画 `exclude_direct` 的 MF、BP、CC 曲线。图中数字为同色峰值，星号对应最早达到最大值的阈值。脚本搜索工程和数据盘的 `outputs/latence_nbs_eval/cosmos_rare_beta_v096`，核对同一评估中的两种方法、每条曲线的 1,001 个阈值和峰值表。可用 `--search-root` 指定搬迁后的评估目录，或用 `--curves` 指定三份曲线表。加 `--candidate-mask all_candidates` 可画包含直接上下文边的敏感性对照。

## 缺阈值曲线时复用原打分

绘图脚本会指出缺少的域。已安装的 `Eval_v096_RareBeta` 可以读取配对打分，补出两个掩码下的曲线。以 BP 为例：

```bash
E=notebooks/Eval_v096_RareBeta/cosmos_priority.py
python -u "$E" --task bp --betas 1 --min-test-positive 1 \
  --out outputs/latence_nbs_eval/cosmos_rare_beta_v096
```

按缺少的域替换 `--task` 为 `mf` 或 `cc`。评估器会查找同目录的 `<task>_plan.json` 和 `<task>_full.tsv`。有多个运行目录时，通过 `--run-dir` 指定两件文件所在目录。参考轴迁移时可用 `--export-dir` 指定该域的轴目录，包含 `manifest.json`、`protein_ids.txt` 和 `go_ids.txt`。LATENCE 读取上述归档 step 的独测分数和导出清单，冻结标签读取 `unidata_with_exp_train_pseudo.pkl`。

包内的实测汇总表已从归档重建并核对完整。原始配对打分 TSV 保存在服务器，完整曲线由对应服务器报告生成。
