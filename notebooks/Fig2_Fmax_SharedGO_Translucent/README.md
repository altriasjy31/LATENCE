# Fig. 2 shared GO frequency plot

在 LATENCE 项目根目录运行。需要 Python、NumPy 和 Matplotlib。

```bash
D=notebooks/Fig2_Fmax_SharedGO_Translucent
python "$D/plot_frequency_hexbin.py" --out outputs/fig2_f1_sharedgo_translucent
```

每个域内的对比方法共享同一批可评估 GO。顶部只按 GO ID 统计一次训练注释数，采用 `log10(1+n)` 变换，刻度显示原始注释数。MF、BP、CC 各使用本域的 GO 集合。

主图的浅色 hexbin 汇总所有方法的逐 GO F1，每个方法的观测权重是方法数的倒数。每格计数等于各方法在该格内的 GO 数的平均值。所有格的计数之和等于本域的 GO 数。

彩线分别展示各方法在自己的全域峰值阈值下的局部等权 F1。默认滑窗全宽为 0.65 个对数单位，至少包含 30 个 GO。各方法使用同一个 GO 频次窗口，支持 `--window-width` 与 `--min-go`。各方法通过颜色和点形区分。曲线上的符号用于识别方法，仍处于对应的滑窗曲线上。主图上方的读数框标示各方法在本域的全域 Macro-Fmax，单位是百分数。读数框采用 72% 不透明度的白色底板，文字和符号沿用原色。程序在各域分别选位，优先避开趋势线，再减少框内的六边形计数。保留两位小数。

默认复用五法三域原始逐 GO 报告，LATENCE MF、BP、CC 分别使用 step 8160、9600、7200。每个报告目录包含 `per_go.tsv.gz`、`Fig2_primary.tsv` 和 `run.json`。脚本校验 GO 集合、train/test 支持、全域指标与检查点。报告移位后用 `--report task/Method=DIR` 覆盖，可重复传入。若更换评估，使用含同批 `full_fixed_metrics.tsv`、`rare_fmax_peaks.tsv` 和 `rare_fmax_inputs.json` 的 `--data` 目录。

输出各域 PNG、PDF、SVG 以及全域阈值、逐 GO 数据和局部趋势 TSV。选择多域时还输出一张合并图。随包含 BP 五法的实测预览。

```bash
python "$D/plot_frequency_hexbin.py" --bp-preview --out outputs/fig2_f1_sharedgo_translucent_bp_preview
```

若已有对齐的真值和预测 NPY，可用同目录的 `compute_window_fmax.py` 重扫每个窗口的 β=1 阈值。运行 `--help` 查看所需文件。将生成的 TSV 通过 `--window-peaks` 传给主脚本，即可用同色虚线叠加该方法的滑窗 Macro-Fmax。计算和绘图使用一致的窗口宽度与最低 GO 数。


## COSMOS 逐 GO F1 来源

优先读取服务器原 full-fixed 报告的 `f1_at_all_threshold_pct`。若 BP 或 CC 缺少原始报告，随包覆盖表可以由 `scored_pairs`、`scored_positive` 和完整测试阳性数复算 COSMOS 在阈值 0 的逐 GO F1。原评估使用严格 `score > t`。阈值 0 时所有有分数配对产生调用，弃权分数为零。公式为 `200 × scored_positive / (scored_pairs + test_positive_count)`。

BP 和 CC 的复算均值分别为 0.729522555567% 和 0.908027599646%，与各自的全域峰值相符。程序复核均值、Macro-AP、GO ID 和训练与测试支持。输出 `global_operating_points.tsv` 的 `f1_source` 字段标记来源。覆盖表来自 `Fig2_FullFixed_COSMOS/data/COSMOS_full_per_go_AP.tsv.gz`，SHA-256 为 `ac618b90798a5e00c5c8bb444299f00a16d8b7c27a1957da0179395a7c9a30e9`。

MF 在阈值 0 的 Macro-F1 为 0.595736184680%，全域峰值为 0.797799339785%。若 MF 原报告已经生成，用 `--report mf/COSMOS=DIR` 指向该目录。若缺逐 GO F1 文件，使用此前的评估代码和已有的 MF COSMOS 打分文件补出报告。

```bash
C=notebooks/Fig2_FullFixed_COSMOS
python -u "$C/evaluate_cosmos.py" --tasks mf --out outputs/fig2_cosmos_f1_recovery
python "$D/plot_frequency_hexbin.py" \
  --report mf/COSMOS=outputs/fig2_cosmos_f1_recovery/mf \
  --out outputs/fig2_f1_sharedgo_translucent
```
