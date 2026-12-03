# Fig. 2a 绘图目录 · v096 / 1201

目录名沿用论文图号，后半段描述本次更新的图形组合。当前实测比较属于 Fig. 2a。项目原有评估脚本可以继续放在 `notebooks/` 根目录。

| 目录（位于 `notebooks/`） | 脚本产物 | 评价范围 |
|---|---|---|
| `Fig2a_IndGO22_AllGO/` | MF / BP / CC 全量小提琴和聚合标记 | 固定 GO 轴上有测试阳性的 GO |
| `Fig2a_IndGO22_RareGO/` | MF / BP / CC 低频小提琴和聚合标记 | 训练 core 支持数 1–5 且有测试阳性的 GO |
| `Fig2a_COSMOS_FewShot/` | COSMOS 和 LATENCE 的两张配对图 | 官方 few-shot 可映射候选，分别保留或排除直接上下文边 |
| `_fig2a_v096/` | 一套共用绘图和评估代码、输入表，以及后续方法的导入目录 | 全量与低频图复用同一份方法数据 |

## 放进服务器工程

将 `LATENCE_v096_Fig2a_notebooks_full.zip` 放入服务器 `latence-project/` 根目录，执行一次解压。

```bash
unzip -n LATENCE_v096_Fig2a_notebooks_full.zip
```

三个图组的 `outputs/` 已包含四张实测图及对应的 SVG、PDF、PNG、TSV。共用源码在 `_fig2a_v096/src/`，实测输入在 `_fig2a_v096/data/`。

## 运行单个图组

当前 Python 环境已有 numpy、scipy、pandas、matplotlib 时可直接运行。新环境可执行 `python -m pip install -r notebooks/_fig2a_v096/requirements.txt`。

```bash
python notebooks/Fig2a_IndGO22_AllGO/plot.py
python notebooks/Fig2a_IndGO22_RareGO/plot.py
python notebooks/Fig2a_COSMOS_FewShot/plot.py
```

命令默认更新本图组的 `outputs/`。可用 `--out` 指定另一个输出目录，用 `--formats svg pdf` 选择格式。Jupyter 中也可从工程根目录用 `%run notebooks/Fig2a_IndGO22_RareGO/plot.py`。共用路径由脚本自身位置确定。

## 后续方法放在哪里

DeepGOZero、DeepGO-SE、DPFunc、ProGO-PSL 的 NPY 沿用原有导入器 `notebooks/_fig2a_v096/src/import_npy.py`。仍需有序蛋白轴、GO 轴和冻结参考。把验证过的每个方法及分支写到 `notebooks/_fig2a_v096/imports/<方法>/<mf|bp|cc>/`，其中 `per_go.tsv` 会被两张 Ind GO22 图自动读取。若已有独立的导入目录，可传入 `--imports /实际路径`，或用 `--extra-per-go /path/to/normalized.tsv` 读一张表。每个方法每域选择一份有效结果。COSMOS 沿用专属候选和检查点。

## 12 月 1 日代码核对结果

- 附件源码根为 `latence-project/`。源包没有收录顶层 `notebooks/` 或新逐 GO TSV，服务器已有文件可继续沿用。
- `nbs_models/nbs_protein_go/nbs_pg/evaluation_report_v096.py` 的 SHA-256 为 `b81508641d102a58e039be1a978ee58641a9f5deee2afed90f6f8d82ad2a23b8`，与先前用来计算 Fig. 2a 的版本一致。
- `MZSGO_v096_deployment.md` 登记的导出位置为 `outputs/latence_nbs_eval/mzsgo_v096_exports/{bp,mf,cc}/`，包含 `probabilities.npy`、有序 ID 轴及可评分掩码。文档给出的聚合表位置为 `outputs/latence_nbs_eval/mzsgo_macro_v096/mzsgo_metrics.tsv`。此次 ZIP 未附这些服务器产物。现图沿用归档日志均值；取到原分数和轴后可按原协议补逐 GO 分布。导入时保留 GO 可评分掩码及缺失原因，以区分有输出的列和已补零的列。
- ENGINE 仍使用已归档的重训结果。COSMOS 的两项 few-shot 比较保持各自的有效候选和分母。单纯整理目录不会产生新的性能测量。
