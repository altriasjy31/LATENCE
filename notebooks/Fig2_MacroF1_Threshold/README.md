# Fig. 2 · Macro-F1 随分数阈值的变化

MF、BP、CC 三个面板使用相同的坐标尺度。横轴是分数阈值 (t)，纵轴是该阈值下逐 GO 等权的 Macro-F1（%，β=1）。曲线直接读取评估导出的 `macro_fbeta_pct`。星号是各方法达到峰值的阈值，同峰取最小 (t)。每个面板下方按图例顺序列出四种方法的 Macro-Fmax，粗体表示该域最高值。

数据采用 `ind_test / full_fixed / all` 和测试阳性数至少为 1 的统一 GO 分母。按 (score > t) 从 0 到 1 扫描 1,001 个实测阈值，测试集峰值用于描述性比较。图的起点和终点均读取阈值表。

## 在服务器绘图

在 `latence-project` 根目录执行。需要 Python 3.10+、NumPy 和 Matplotlib 3.6+。

```bash
unzip -o LATENCE_v096_Fig2_MacroF1_Threshold.zip
D=notebooks/Fig2_MacroF1_Threshold
python -u "$D/plot_macro_f1.py" --tasks mf bp cc --out outputs/fig2_macro_f1
```

BP 复用包内表。MF、CC 沿用 Macro PR 的查找逻辑，从工程和数据盘的 `outputs/latence_nbs_eval` 中各取最近的完整报告。输出包括 SVG、PDF、PNG、`*_peaks.tsv` 和 `*_inputs.json`。另存的阈值表可通过 `--search-root` 提供目录。只画 BP 时省略 `--tasks` 即可。

## 复现已回传的三域运行

`fig2_macro_pr.zip` 记录的 LATENCE step 为 MF 8160、BP 9600、CC 4080。若要固定使用这一版已核对的报告：

```bash
D=notebooks/Fig2_MacroF1_Threshold
R=/home/dataset-assist-0/datafile/latence-dataset/outputs/latence_nbs_eval/rare_beta_v096
python -u "$D/plot_macro_f1.py" --tasks mf bp cc --curves \
  "$R/run_20261203T061248Z_0c0dceaa/fbeta_thresholds.tsv.gz" \
  "$D/data/bp_macro_pr_curves.tsv.gz" \
  "$R/run_20261203T061605Z_11bf00c1/fbeta_thresholds.tsv.gz" \
  --out outputs/fig2_macro_f1
```

回传的 ZIP 包含旧图、星标表和来源路径。完整的 MF、CC 阈值曲线仍在上述服务器报告内。包中的预览使用实测 BP 数据。
