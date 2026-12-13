# Fig. 2 · 全域与 Rare 逐 GO AP 合图

在原 LATENCE_v096_Fig2_FullFixed_COSMOS.zip 安装目录上解压本更新包。两种布局都复用 MF/BP/CC 的完整独测结果，以及指定的 CC LATENCE 更新报告。代码从同一份全域逐 GO AP 中按域内冻结训练频次 Q25 筛选 Rare，再将两侧均值、GO ID 和分母与原报告核对。

- split 每个方法占一个横轴位置，左半是 All GO，右半是 Rare GO。
- side-by-side 每个方法在同一横轴刻度两旁画两个较窄的整小提琴。
- 两侧粗横线是对应集合的逐 GO 等权平均值。Rare 是 All 的子集，宽度均按各自密度峰值标准化，反射 KDE 采用共同的 3 AP 百分点带宽。小样本组额外显示实际点，水平位置仅用于错开。

```bash
unzip -o LATENCE_v096_Fig2_Paired_Violin.zip
D=notebooks/Fig2_FullFixed_COSMOS
CC=/home/dataset-assist-0/datafile/latence-dataset/outputs/fig2_latence_cc_step7200

python -u "$D/plot_fig2.py" --figure per-go --distribution paired \
  --latence-cc-report "$CC" --out outputs/fig2_cc7200_paired_violin
```

若实际的 CC 报告另存，替换 CC 为含 run.json 和 per_go.tsv.gz 的评估结果目录。出图时新增 --violin-layout side-by-side 可比较双整形布局。指定不同的 --out 可分别保存各自的绘图记录。只画包内实测 BP 时可用 --tasks bp 并省略 --latence-cc-report。

本包两张 BP 预览使用实测 AP。完整三域图读取服务器已生成的全域逐 GO 文件，CC 使用上面指定的 step 7200 报告。原汇总数字和域内样本数可在同次输出 TSV 中核对。
