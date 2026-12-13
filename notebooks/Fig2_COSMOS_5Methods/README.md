# Fig. 2 · 含 COSMOS 的五方法比较

LATENCE、InterLabelGO、MZSGO、ENGINE 和 COSMOS 在同一批 COSMOS 官方 few-shot 图可映射的蛋白–GO 配对上评估。每域使用 v096 `ind_test` 的 `prop_annotations` 作真值，默认对五种方法共同排除已有直接上下文边的配对。三个图共用同一份报告，因此逐 GO AP、Macro-AP 和 Macro-Fmax 的 GO 分母可逐项核对。Rare 沿用完整冻结训练词表的 Q25 和测试阳性条件。

默认的 LATENCE 独测分数为 MF step 8160、BP step 9600、CC step 4080，与此前三域主图使用的归档分数一致。这里的数值对应 COSMOS 映射子集。Macro-F1 使用 β=1 和 `0:0.001:1` 的严格阈值 `score > t`。COSMOS 的 AP 使用原始 logits，F1 将 logits 与 `logit(t)` 比较。其他方法按既有概率输出计算。

## 运行

把 ZIP 放到服务器的 `latence-project` 根目录。需要 Python 3.10+、NumPy、Pandas、SciPy、scikit-learn 和 Matplotlib 3.6+。包内已有冻结评估代码和阈值内核，服务器提供先前导出的预测文件。

```bash
unzip -o LATENCE_v096_Fig2_COSMOS_5Methods.zip
D=notebooks/Fig2_COSMOS_5Methods
python -u "$D/evaluate.py" && python -u "$D/plot_fig2.py"
```

评估输出到 `outputs/fig2_cosmos_5methods_data/exclude_direct/{mf,bp,cc}`。每域包含 `per_go.tsv.gz`、`Fig2_primary.tsv`、`fbeta_thresholds.tsv.gz` 和 `run.json`。域评估完成后才发布该目录。同样的命令会复用已完成的域。更换预测或输入来源时，用新的 `--out` 存放评估，再给绘图入口传入相应的 `--report`。

三张图输出到 `outputs/fig2_cosmos_5methods`，均提供 PDF、SVG、PNG 和可回交的合并指标表。

| 输出文件前缀 | 内容 |
|---|---|
| `Fig2_COSMOS_perGO_AP_all` | 逐 GO AP 小提琴与标明 Macro-AP 的粗横线。设置 `--distribution rare` 可画 Rare 组。样本少于五个 GO 的组使用逐 GO 点 |
| `Fig2_COSMOS_summary` | Macro-AP、Macro-Fmax 和 Rare Macro-AP 的分组柱图 |
| `Fig2_COSMOS_MacroF1_threshold` | 三域 Macro-F1 随阈值变化的曲线，星号旁标注峰值 |

只跑一个域时，两个命令都传 `--tasks bp`。如需保留直接边的敏感性对照，评估和绘图都传 `--candidate-mask all_candidates`。报告记录 GO 数和样本数，图中的数字优先用于指标。

## 已有分数的位置

COSMOS 需要每域现有的 `<task>_plan.json` 和 `<task>_full.tsv`，评估器会在工程及数据盘的 `outputs/latence_nbs_eval` 下查找。路径迁移或找到多个候选目录时，可重复传 `--cosmos-run bp=/path/to/existing_run` 等参数。MZSGO 读取 `mzsgo_v096_exports/<task>` 中的冻结轴、概率矩阵和校验清单，迁移时可指定 `--mzsgo-export-dir`。InterLabelGO 读取原 TSV，ENGINE 读取原评估 pickle，LATENCE 读取冻结概率 NPY。预测迁移时可分别指定 `--interlabel-tsv task=PATH`、`--engine-pkl task=PATH` 和 `--latence-score task=PATH`。

如需改用更新后的 CC LATENCE，可显式传 `--aligned-npy LATENCE:cc=PATH`、`--aligned-proteins LATENCE:cc=PATH` 和 `--aligned-go LATENCE:cc=PATH`。此时按两条 ID 轴重排全域概率，预测文件的路径和哈希会进入报告。
