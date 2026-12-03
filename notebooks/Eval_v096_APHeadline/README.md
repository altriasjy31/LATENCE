# LATENCE v096 · Fig. 2 AP 主表

`Fig2_AP_headline.tsv` 采用 Ind test 的固定蛋白 × GO 轴，按域、方法报告全域 Macro-AP、全域 Macro-Fmax 和 Rare Macro-AP（数值单位均为 %）。全域 Macro-Fmax 沿用原 v096 的 0.001 网格。Rare 按各域冻结训练频次 Q25 划定，只纳入至少有一个测试阳性的 GO。BP/MF/CC 的训练支持分别为 1–3/1–2/1–3，可评 GO 分别为 219/82/24。AP 对每个 GO 在共同候选蛋白上计算后等权平均。Rare Fmax、小 β、Recall@10 和固定宏精确率下的召回可从三域 Rare operating-points 归档读取。

表内两处 NA 对应 MZSGO 的 MF 和 CC Rare Macro-AP。同一方法旧日志的 1–5 或 1–9 组使用不同分母。从最近一次服务器运行已验证使用的同一批原分数重新计算即可。包内附此前评估用的冻结读取器、归档 AP 函数和校验字段，只需本 ZIP 与服务器已有输出。

在 `latence-project` 根目录执行：

```bash
unzip -n LATENCE_v096_fig2_ap_headline.zip
python -u notebooks/Eval_v096_APHeadline/fill_mzsgo_rare_ap.py
```

输出目录默认是 `outputs/latence_nbs_eval/fig2_ap_headline`，可用 `--out` 指定新目录。补算结果包括主表和 106 个 GO 的 MZSGO 逐 GO AP。文件移位时可用 `--data-root`、`--mzsgo-export-dir`、`--metadata-file`、`--reference-dir`、`--protein-axis TASK=PATH` 显式定位。代码核查原预测 SHA、冻结训练频次、参考标签及两条 ID 轴，供结果追溯。附带的 `sources.json` 记录归档哈希和补算输入契约。

已运行上一版 `Eval_v096_RareBeta/evaluate.py` 的域，也可以在对应的服务器 `Fig2_primary.tsv` 中读取 `group=rare` 的 `macro_ap_pct`。此时只需更新两处 NA。
