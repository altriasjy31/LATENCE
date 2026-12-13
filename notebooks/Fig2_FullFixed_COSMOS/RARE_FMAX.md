# Fig. 2 · Rare Macro-F1 阈值曲线

在原 Fig2_FullFixed_COSMOS 目录上解压。脚本读取既有阈值表的 Rare 行，沿用三域完整独测真值、训练支持 Q25、测试至少一个阳性、β=1、严格 score > t 和 0 到 1 的 0.001 网格。Rare 组与 paired violin 右侧一致。每种方法用自己的单一分数阈值扫过 Rare 的所有 GO，先逐 GO 算 F1 再取等权均值。

在 latence-project 根目录运行。脚本复用既有报告，无需重新评估或推理。

```bash
unzip -o LATENCE_v096_Fig2_Rare_Fmax.zip
D=notebooks/Fig2_FullFixed_COSMOS
CC=/home/dataset-assist-0/datafile/latence-dataset/outputs/fig2_latence_cc_step7200

python -u "$D/plot_rare_f1.py" --latence-cc-report "$CC" \
  --out outputs/fig2_cc7200_rare_macro_f1
```

默认三域五法共用纵轴尺度，各方法峰值使用星标，各域前两名在峰旁显示数值。用 --peak-labels all 标出全部五法数值。峰值表导出五法的 Rare Macro-AP、Rare Macro-Fmax、最佳阈值和该阈值下的宏精确率、宏召回率。测试集最优阈值是描述性读数。

原四法的报告按此前全域来源查找。报告迁移时可用 --baseline-run mf=PATH、--baseline-run cc=PATH。COSMOS 默认读 outputs/fig2_cosmos_full_fixed_data/{mf,bp,cc}，迁移时传 --cosmos-report。仅画 CC 可加 --tasks cc 并继续传 --latence-cc-report。缺少任一方法的曲线时会提示具体输入。

包内的 BP 预览用已回传的四法实测 Rare 阈值表。三域五法完整版读取服务器的路径和 CC step 7200 报告。
