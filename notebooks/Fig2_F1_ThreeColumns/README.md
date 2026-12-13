# Fig. 2 MF、BP、CC 三列排版

在 LATENCE 项目根目录运行。需要 Python、NumPy 和 Matplotlib。合并图的 SVG 直接生成。安装 Inkscape 可同时导出合并图的 PDF 和 PNG。

```bash
D=notebooks/Fig2_F1_ThreeColumns
python "$D/plot_fig2_columns.py" --out outputs/fig2_f1_three_columns
```

- `Fig2_F1_MF_BP_CC_columns` 是五法三域 F1 横排版。
- `Fig2_AP_F1_two_layers` 是两排合并版。上排复用 All GO 与 Rare GO 的成对小提琴图。下排为连续训练频次、逐 GO F1 hexbin 和局部等权 F1 曲线。
- 上下两排的 MF、BP、CC 坐标框使用相同的列边界。下排的 Global Macro-Fmax 读数条位于各域 F1 坐标框上缘，方法由共享图例的颜色与符号识别。

默认数据来自用户回传的 `fig2_f1_sharedgo_translucent.zip` 和此前的 `fig2_cc7200_paired_violin.zip`。LATENCE 使用 MF step 8160、BP step 9600、CC step 7200。脚本校验三域五法记录、评估目录、可评 GO 集合、全域与逐 GO 指标的一致性。

可用 `--f1-dir` 指向含 `continuous_per_GO.tsv.gz`、`global_operating_points.tsv` 和 `local_mean_F1.tsv` 的导出目录。用 `--ap-dir` 指向配套的 paired split SVG、metrics TSV 和 inputs JSON。使用同一次评估的参考结果生成两排图。
