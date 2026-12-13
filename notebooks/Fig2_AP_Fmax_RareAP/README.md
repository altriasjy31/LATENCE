# Fig. 2 · Macro-AP、Macro-Fmax、Rare Macro-AP

本目录独立运行。数据来自已核验的 v096 固定词表结果，包含 LATENCE、InterLabelGO、MZSGO、ENGINE。左到右为 MF、BP、CC，每个子图的横轴为方法。主图每个方法并列三项指标，分别是全域 Macro-AP、全域 Macro-Fmax、Rare Macro-AP。Macro-Fmax 采用 β=1，沿用严格 `score > t` 和原 v096 的 0.001 阈值网格。Rare 按冻结训练 Q25 划分，只纳入有测试阳性的 GO。Fig. 3 的训练 1–5 组继续由 few-shot 评估使用。

`Fig2_rare_AP_violin` 每个小提琴使用单个方法、单个分支的原始逐 GO AP。核密度在 0 与 100 两端反射，宽度按各自峰值缩放。粗横线是逐 GO AP 的算术平均，即主图同组的 Rare Macro-AP。图内省略 GO 数，在制图校验中保留分母、GO ID、训练频次、测试阳性数和均值核对。所有图使用百分数。

## 直接画图

在工程根目录解压。Python 3.10+，NumPy，Matplotlib 3.6+。默认生成 SVG、PDF、PNG。SVG 保留文字对象，PDF 嵌入 TrueType 字体。三域版宽 180 mm。

```bash
unzip -n LATENCE_v096_Fig2_AP_Fmax_RareAP.zip
D=notebooks/Fig2_AP_Fmax_RareAP
python "$D/plot_fig2.py" --out outputs/fig2_ap_fmax_rareap
```

可用 `--tasks bp` 或 `--tasks cc` 画单域，`--figure headline` 或 `--figure violin` 画指定图，`--formats svg pdf` 只保存矢量图。已有同格式的完整数据可传 `--summary` 和 `--per-go`。方法继续增加时，在表内补齐对应数据后用 `--methods LATENCE InterLabelGO MZSGO ENGINE METHOD`。COSMOS 现有的条件候选结果使用它自己的配对协议，建议单独呈现。

## CC 的后续 checkpoint

随包预览的 CC LATENCE 使用已核验 step 4080（epoch 85）。要替换成更新的 CC checkpoint，传入同一独测队列上的完整原概率矩阵和该矩阵的两条有序 ID 轴。在服务器工程根目录：

```bash
D=notebooks/Fig2_AP_Fmax_RareAP
python "$D/export_cc_update.py" \
  --predictions /path/to/cc_eval/full/nbs_ind_test_prob.f32.npy \
  --protein-ids /path/to/cc_input/protein_ids.txt \
  --go-ids /path/to/cc_task_go_ids.txt \
  --prediction-manifest /path/to/cc_eval/full/nbs_full_task_prediction_manifest.json \
  --out outputs/fig2_cc_new_checkpoint

python "$D/plot_fig2.py" \
  --cc-update outputs/fig2_cc_new_checkpoint \
  --out outputs/fig2_ap_fmax_rareap_updated
```

如果手头只有原分数和 ID 轴，用 `--step STEP` 代替 `--prediction-manifest`。数据盘迁移时可指定 `--data-root`，或指定 `--reference-dir` 指向原独测标签导出目录。该入口复用原 v096 参考标签与 AP、Fmax 算法，按 ID 对齐概率，计算三个标量和逐 GO AP。生成的目录含单行 `Fig2_AP_headline.tsv`、`rare_per_go_ap.tsv.gz` 与 `sources.json`。绘图时由 `--cc-update` 只替换 CC LATENCE，其余方法与域仍从原表读取。若已有新版汇总与逐 GO AP，可直接按相同字段整理进该目录。只有汇总时，可用 `--figure headline` 先画主图。

输出目录的 `plot_inputs.json` 记下使用的表、更新目录及可获得的 CC checkpoint。图内不占用空间标注 checkpoint。
