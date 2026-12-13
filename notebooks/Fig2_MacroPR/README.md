# Fig. 2 · Macro PR 曲线与 Macro-Fmax 星标

这是逐 GO AP 小提琴图的配套分面，沿用方法配色、四边框和朝内的刻度。本包已有 BP 四种方法的完整曲线，真实数据来自 `rare_beta_v096.zip` 的 `fbeta_thresholds.tsv.gz`。展示的是全域、固定词表、β=1 的比较。

对于每个阈值 t，曲线坐标为逐 GO 等权的 `(Macro-R(t), Macro-P(t))`。星标使用逐阈值表中平均逐 GO F1 最高的 t。求平均前为每个 GO 分别计算 F1，曲线坐标的调和平均属于另一项统计。达到相同峰值时取最小阈值。画面统一以 `(Macro-R, Macro-P) = (0%, 100%)` 为空预测显示端点。空心圆表示这个约定，曲线从此处以实线连接首个非零召回的实测点，并按阈值顺序延续。阈值表保留无调用 GO 对精确率贡献为零的定义，星标和各项指标均使用原始数据。图下方给出星标对应的实际 Fmax，`*_peaks.tsv` 另记录 t 和坐标。测试集峰值用于描述独测表现。Macro-AP 仍为逐 GO AP 的等权平均。

## 自动生成三域合图

需要 Python 3.10+、NumPy 和 Matplotlib 3.6+。从 `latence-project` 根目录执行：

```bash
unzip -o LATENCE_v096_Fig2_MacroPR_AutoFind.zip
D=notebooks/Fig2_MacroPR
python -u "$D/plot_macro_pr.py" --tasks mf bp cc --out outputs/fig2_macro_pr
```

BP 使用包内核验的四方法曲线。MF、CC 按运行时间优先选各域最近的完整曲线表，在工程的 `outputs/latence_nbs_eval`、数据盘的 `/home/dataset-assist-0/datafile/latence-dataset/outputs/latence_nbs_eval` 和工程下解压的 `rare_beta_v096` 中查找 `fbeta_thresholds.tsv.gz` 或 `fbeta_thresholds.tsv`。每域从同一个报告读取四种方法，要求 `full_fixed/all`、β=1、测试阳性 ≥1，且每种方法都有 0 到 1、步长 0.001 的全部 1,001 个阈值。若同目录有 `Fig2_headline.tsv`，一并核对峰值与阈值。

控制台打印实际采用的文件与可查到的 LATENCE step，`Fig2_macro_PR_mf_bp_cc_inputs.json` 保留每域来源。检查 CC 的 step 是否与预期检查点一致。脚本同时生成 SVG、PDF、PNG 和星标表。

只画 BP 的原命令可直接使用：

```bash
python "$D/plot_macro_pr.py" --out outputs/fig2_macro_pr
```

## 指定报告目录或单个文件

报告另存时，可把共同父目录交给 `--search-root`。多处报告可以重复传此参数。也可以传入具体的运行目录。

```bash
python "$D/plot_macro_pr.py" --tasks mf bp cc \
  --search-root "$PWD/outputs/latence_nbs_eval" \
  --search-root /home/dataset-assist-0/datafile/latence-dataset/outputs/latence_nbs_eval \
  --out outputs/fig2_macro_pr
```

`--curves` 仍可显式指定所有域的阈值表。可提供一个含多域的表，或多个表，确保每个域、方法和阈值恰好出现一次。用 `--summary` 可传同次运行的全域汇总表来复核星标。

## 只补缺失的域

若提示 MF 缺完整阈值表，且对应的预测已导出，可用已安装的 RareBeta 评估包重新扫描现有分数：

```bash
E=notebooks/Eval_v096_RareBeta/evaluate.py
python -u "$E" --task mf --methods LATENCE InterLabelGO MZSGO ENGINE \
  --betas 1 --min-test-positive 1 \
  --out outputs/latence_nbs_eval/rare_beta_v096
```

仅缺 CC 时用 `--task cc`。该入口默认使用归档 LATENCE 分数，MF 为 step 8160，CC 为 step 4080。`--latence-score` 用于迁移同一归档分数，评估器会核对哈希。若要画新 CC 检查点，需有其完整的独测概率及匹配的蛋白和 GO 轴，按同一口径导出阈值表后再作图。之前的 Rare Operating Points 摘要及峰值表只含稀有组统计，三域 Macro PR 使用各域全词表阈值表。
