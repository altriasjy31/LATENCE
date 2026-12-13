# LATENCE v096 Dark–Weak 五法预测与评估

适用方法为 **LATENCE、InterLabelGO、MZSGO、ENGINE、COSMOS**，任务为 MF、BP、CC。预测入口在 `dark_weak.py`，训练词频和 Macro-Fmax 内核沿用 Fig. 2 已用版本。原项目的训练配置、模型和数据文件由服务器提供。

**LATENCE 的 CC 训练已全部完成。** Fig. 2 已归档的 CC 独测结果来自 step 7200，示例也使用这个检查点。若评估训练结束时的 CC 权重，按服务器记录填写 `methods.LATENCE.cc.step`，并指定对应的 `checkpoint_reference` 或 `checkpoint`。

## 评估沿用的划分

T0 队列沿用原构建的 2022 Dark ∩ Weak 交集与当时的蛋白标识。原筛选要求 `dark_matter` 且无已有实验注释。T1 证据沿用冻结构建产物中的同序列配对和跨来源新颖性过滤。三个面板均读取 `annotations` 中的直接 GO。

| 面板 | 原评估 split | 用途 |
|---|---|---|
| `future_exp` | `dark_weak_test_exp_direct` | **主面板。** 未来实验新增直注释，扣除 2022 同序列 GO 和 IPR 已经蕴含的功能 |
| `future_ipr` | `dark_weak_test_ipr2go_direct` | 未来新增的 InterPro2GO 计算证据 |
| `future_union` | `dark_weak_test_direct` | 前两者取并集，保留重叠审计 |

`prepare` 使用冻结的 GO 顺序和旧蛋白 ID，逐条比对完整历史序列 SHA-256。`followup_ids` 从上述三个已发布 split 只读蛋白 ID，适合先跑回顾性对照。`historical_all` 对冻结 T0 名单中的全部蛋白导出预测。切换范围时使用独立 `run_dir`。两种范围都在同域的 **完整 2022 候选 GO 轴** 排名，合并 GO 别名，去掉本体根。T1 标签 pickle 由 `evaluate` 单独读取。

## 在完整历史队列上测试

在服务器项目根目录执行下面的 BP 命令。源配置使用已通过 176 条查询预检的 `config.resolved.json`。解析器将查询范围切换到 `historical_all`，使用同级的 `historical_all_v1` 运行目录。实际蛋白数读取本次冻结的 `unified/protein_ids.txt`。

```bash
D=notebooks/DarkWeak_v096
C="$D/config.bp.full.json"
python -u "$D/resolve_server_inputs.py" --config "$D/config.resolved.json" \
  --out-config "$C" --report server_inputs_bp_full.tsv --tasks bp --historical-all --prepare
```

按报告确认 BP 全量 `query_inputs=prepared` 和 `LATENCE.msa_index=verified_query_tokens`，并确认训练 ESM 缓存全覆盖或已有可构建的补充缓存。解析器也会查找之前 MSA view 中记录的原始索引。多个原始索引需要合并时，沿用原索引顺序和重复项规则，逐条验证查询序列再登记新 view。报告 `historical_ipr` 与 `followup_ipr_observed` 两行对应当前冻结建库的 IPR 标签矩阵。完整 BP 的一份 FP32 预测数组预计约 3.4 GB，另有 Stage 1 特征与中间产物。

```bash
set -o pipefail
python -u "$D/dark_weak.py" --config "$C" predict --tasks bp --methods LATENCE \
  2>&1 | tee dark_weak_bp_full_predict.log &&
python -u "$D/dark_weak.py" --config "$C" evaluate --tasks bp --methods LATENCE --full-cohort
```

`--full-cohort` 核对输入蛋白与完整冻结名单一致，再生成以下读出。

| 产物 | 评估口径 |
|---|---|
| `full_cohort_retrieval.tsv`、`full_cohort_per_go.tsv.gz` | 对有随访阳性的 GO，在全部历史候选蛋白中做检索。分别使用实验新增、IPR 新增和并集参考，报告逐 GO 等权 Recall@K、并列区间和评分覆盖 |
| `retrieval.tsv`、`panel_inventory.tsv` | 按蛋白检索 GO。原三个随访面板之外纳入 `historical_ipr`（2022 年已有 IPR2GO 直接证据）和 `followup_ipr_observed`（精确序列匹配的 2025 年全部可映射 IPR2GO 直接证据，含保留项）。历史 IPR 和随访全部 IPR 的读出用于一致性分析 |
| `macro_metrics.tsv` | 三个未来新增证据面板上的原有 Macro-AP 与 Macro-Fmax 评估 |

全队列充当候选池。随访未观测的配对保留为未知；Recall@K 的分母来自已观测阳性。扩大到 MF、CC 时，在输入解析、预测和评估都显式传入相同任务列表。

## 先核查，再在 BP 跑一个闭环

将 ZIP 解压到服务器的 `latence-project/` 根目录。主控和评估需要 Python 3.9+、NumPy 和 SciPy。`export_t0_side_inputs.py` 及部分历史 pandas pickle 需要 pandas。各模型的 Python 路径可以在 `methods.<方法>.common.python` 指向原环境，或用域配置覆盖。使用原项目可信的本地源码、模型和 pickle。

### 示例路径尚未填写时

`preflight` 若提示 `inputs/<task>/input_manifest.json` 尚未生成，可先自动尝试恢复路径并准备 BP 查询。此步骤读取已有图清单和历史数据，在 CPU 上检查，写出独立的配置副本及报告。首次使用可先在下方复制 `config.example.json`，已有 `config.server.json` 时直接复用。

```bash
D=notebooks/DarkWeak_v096
cp -n "$D/config.example.json" "$D/config.server.json"
python -u "$D/resolve_server_inputs.py" --config "$D/config.server.json" \
  --out-config "$D/config.resolved.json" --report server_inputs_bp.tsv --tasks bp --prepare
```

程序按原图清单的 SHA-256 匹配 Stage 1 权重，并对照冻结序列检查候选 MSA 是否完整覆盖查询。已知 BP 候选为 `outputs/weak_exp_train_detr/bp_weak_detr_v3_expert_prob_warmstart340_to400/weak_detr_decoder_epoch100.pt`，用训练图清单核对内容。历史序列优先从 `unified_manifest.json` 的 `input_2022_cohort` 定位。`--msa-index /实际路径/index.pkl` 可添加候选，`--asset-root /实际路径` 可补充基线定位目录。报告里的基线路径候选仍需按原模型变体、权重及 GO 顺序确认。

若报告中 `query_inputs` 为 `prepared`、LATENCE 为 `paths_present`，并确认查询 ESM 行已覆盖或已配置补充缓存，从下方 BP 命令继续，将 `C` 设为 `"$D/config.resolved.json"`。若仍有 `blocked` 或 `missing_compatible`，先根据 `server_inputs_bp.tsv` 找对应的输入。`paths_present` 代表所配置路径可读，模型和缓存的完整身份由原生推理检查。

### 已有可运行配置时

```bash
D=notebooks/DarkWeak_v096
cp -n "$D/config.example.json" "$D/config.server.json"
C="${C:-$D/config.server.json}"
python -u "$D/dark_weak.py" --config "$C" preflight --tasks bp
```

先看 `preflight.tsv` 中的 `missing_assets` 和具体路径。示例中的 `FILL_SERVER_PATH` 要换成该服务器实际文件。`paths_present` 表示路径已找到，原生进程会检查权重、运行环境、特征、GO 轴和输出身份。资料不足的方法可稍后补上。

```bash
python -u "$D/dark_weak.py" --config "$C" prepare --tasks bp
python -u "$D/dark_weak.py" --config "$C" predict --tasks bp --methods LATENCE
python -u "$D/dark_weak.py" --config "$C" evaluate --tasks bp --methods LATENCE --out outputs/dark_weak_v096/bp_check
```

五法路径确认后，在三域运行。`predict` 自动复用内容核验通过的同配置导出，失败分支的报错会继续保留，其他方法会继续执行。

```bash
python -u "$D/dark_weak.py" --config "$C" prepare
python -u "$D/dark_weak.py" --config "$C" preflight
python -u "$D/dark_weak.py" --config "$C" predict --tasks mf bp cc
python -u "$D/dark_weak.py" --config "$C" evaluate --tasks mf bp cc --common-scored
```

`--allow-partial` 可在已有部分方法时先产出中间报告，缺失方法在 `method_status.tsv` 留档。`--common-scored` 增加所有本次请求方法共同有分的配对分析，只有待比较方法齐全时才生成。该视图限制共同候选，正例和蛋白分母会变化。`end_to_end` 行保留原始面板分母，用于主结果。`--retrieval-only` 可先导出排名、不读训练频率。每次新评估选择一个新 `--out` 目录。

## 各方法需要的服务器文件

| 方法 | 复用入口 | 配置和缺件 |
|---|---|---|
| **LATENCE** | `scripts/nbs/prepare_nbs_ind_test_inputs.py --mode dark_weak_inference` → `scripts/nbs/train_nbs_full_task_v096.py --stage export`。原生训练数据与模型合同继续生效。 | MF 8160、BP 9600、CC 7200。一般由现有 `eval_stepN/full/nbs_full_task_prediction_manifest.json` 的 `checkpoint_path` 和 SHA-256 定位该步权重，也可显式设置 `checkpoint`。另需各域 Stage 1 权重、历史 MSA binary index、Stage 1 产物目录和原 `resolved_config.json`。若已完成该批 Dark–Weak 输入或预测，设置 `input_dir`，已完成导出再加 `export_manifest`。用原 `msa_index` 核对二进制 query tokens，或提供原缓存确切来源 FASTA。 |
| **InterLabelGO** | 复用项目中 `export_esm_penultimate_v096.py` 的原 `ESM2ResNet` 权重加载和 PLM 缓存读取，运行冻结分类头，输出 GO 概率。也可登记已经导出的 Dark–Weak 原 TSV / NPY。 | 先定位 Ind Test 用过的具体变体、各域 fold、GO 顺序以及是否混合同源或做过本体传播。`interlabel_esm2resnet` 路径适用于原版本确为 ESM-2-3B + ESM2ResNet 的情况，需 `esm_models/model.py`、原分类头和 layers 34/35/36 的缓存。缺缓存时由同源 `plm.py` 与原 `esm2_t36_3B_UR50D.pt` 生成。多 fold 需在 `fold_reduction` 记录原样聚合规则。若原 baseline 用其他推理脚本，可用原版本对本包 `sequences.fasta` 输出，再走导入。 |
| **MZSGO** | 复用 `scripts/nbs/export_mzsgo_unseen_scores.py` 的原模型适配器，传入 Dark–Weak 蛋白、冻结 GO 文本和 T0 InterPro。 | 需三域实际 CAFA5 权重与 MZSGO 源码、T0 `domain_tsv`、`domain_embeddings_qwen_4b.pkl`、ESM-2 650M、固定 revision 的 Qwen3-Embedding-4B。`nlp_model` 可填已有本地路径，`esm_checkpoint` 可指原 ESM 权重。每个 query 都要在 T0 域表显式有一行，已核验无域的蛋白可留空。可随配置登记模型实际 `training_go_ids` 与 `training_protein_ids`，保留原脚本的重合审计。 |
| **ENGINE** | 按归档的 `train.ipynb` 测试单元复用 `GNN_model_EGNN_DSSP_ESM3`、`egnn_<task>.yaml`、原 `PFresGODatasets` 与 `sigmoid(logits)`。也接收旧 `(protein, score, gold)` 的可信 pickle，评估中的真值由 Dark–Weak 元数据单独提供。 | 需 Ind Test 同版本的权重、ENGINE 原生 GO 列以及 2022 查询序列上制作的结构、DSSP/Foldseek 3Di 和相应 ESM 特征。`feature_dir` 是本次任务的输入目录，`feature_fasta` 是实际生成这些文件的 T0 FASTA。`dataset` 填原 `module:Class`，或该仓库中的 `file.py:factory`。若原类只在 notebook 中，放到一个可导入的本地模块即可。入口接受 `(feature_dir, task)`，每条返回 `(esm, structure, tokens, protein_id)`。 |
| **COSMOS** | 使用已归档的 few-shot 公开权重、原有三跳包围子图、关系与图分类器，候选改成 Dark–Weak。 | 需同版 `train.txt`、`relation2id.json` 和 `best_graph_classifier.pth`、COSMOS 源码环境、T0 的 `protein_id → accession` 表。`published_fewshot` 对照既有三域权重与图 SHA-256。图上的非负已知直边在打分时屏蔽。原图没有唯一匹配节点的蛋白或 GO 记为未评分。先看日志里可映射的蛋白和 GO 数量再估算实际用时。 |

LATENCE 若训练时的 ESM cache 已覆盖新查询，可直接沿用。若缺查询行，可填 `esm_penultimate` 目录，或在 LATENCE 对应域添加 `esm` 对象，给出 `esm_source_dir`、`checkpoints` 及 `features_dirs` 或 `esm_checkpoint`，由原导出器生成 `esm_penultimate/manifest.json`。此处各域权重段顺序与训练 manifest 一致。多个历史 MSA 索引可用已有 `scripts/dark_weak/prepare_msa_index_view.py --target-ids <run_dir>/inputs/bp/protein_ids.txt --source-index ... --out-index ...` 建 view。view 生成的 `.manifest.json` 与 index 一起保留。

公开 ENGINE 可参阅 [作者的特征与 CLI 说明](https://github.com/ABILiLab/ENGINE#feature-extraction-and-tool-description)。需要确认学生版本所用结构模型与 ESM 缓存。InterLabelGO 可参阅 [作者的推理入口](https://github.com/QuanEvans/InterLabelGO/blob/main/predict.py)。后者存在同源融合和父项传播分支，比较时按自己的原导出日志锁定配置。

### 批量准备历史域和 accession

若已有包含 `proteins`、`sequences`、`interpros`、`accessions` 的原始 T0 pickle，可在 `prepare` 后运行下式，将生成的 `domains.tsv` 与 `accessions.tsv` 填入配置。源字段不同可以传 `--help` 所示的字段名选项。输入使用历史原表。

```bash
python "$D/export_t0_side_inputs.py" --config "$C" --table /actual/T0_protein_table.pkl --out outputs/dark_weak_v096/t0_side_inputs
```

### 复用已存在的同批预测

通用 NPY 模式读取显式的原行顺序、原列顺序和旧输入 FASTA。预测覆盖可以是目标轴内的子集。若导出的是 accession 等外部 ID，增加 `id_map`，列为 `source_id` 和 `protein_id`，`source_fasta` 使用映射后的 T0 ID。对应来源 FASTA 中应至少包含所有实际有分的 ID，并与当前选择范围的 T0 序列相符。

```json
{
  "kind": "npy",
  "scores": "/actual/dark_weak/scores.npy",
  "protein_ids": "/actual/dark_weak/protein_ids.txt",
  "go_ids": "/actual/dark_weak/go_ids.txt",
  "source_fasta": "/actual/dark_weak/input_T0.fasta",
  "score_space": "probability",
  "origin": "原导出命令、模型版本、权重和特征快照",
  "time_status": "unverified"
}
```

如为 InterLabelGO 原稀疏 TSV，将 `kind` 改为 `interlabel_tsv`，`scores` 指向 TSV/TSV.GZ，列可为 `EntryID, term, score` 或 `protein_id, go_id, score`，可记下 `reported_score_floor` 和 `origin` 中的 top-N。ENGINE 可信旧 pickle 将 `kind` 改为 `engine_pickle`，并保留 `go_ids`。通用 NPY 的 `score_space` 也支持 `logit`。若 NPY 用 NaN 明确表示未评分配对，设置 `allow_unscored_pairs: true`。原 Ind Test 预测只覆盖独测的那批序列，Dark–Weak 的注册按本批目标 ID 和完整 T0 序列核验。

## 回交评估和绘图表

| 产物 | 读法 |
|---|---|
| `retrieval.tsv` | **先看 `panel=future_exp, protocol=end_to_end, k=10`**。`recall_at_k_pct` 为逐蛋白等权均值，另含按阳性对等权的 `micro_recall_at_k_pct`、并列上下界、模型覆盖与全轴分母 |
| `per_protein.tsv.gz`、`positive_ranks.tsv.gz` | 逐蛋白 Recall@K 和逐阳性配对的原分数、排名、并列区间，可重建汇总，也可做蛋白分布图 |
| `macro_metrics.tsv`、`per_go.tsv.gz`、`macro_f1_thresholds.tsv.gz` | 观测直注释的全域/Rare Macro-AP、Macro-Fmax（β=1）、逐 GO AP、F1 和阈值曲线。`min_test_positive=1` 为默认读数，`3` 为小样本敏感性对照。输出百分数，Fmax 阈值在 0–1 |
| `panel_inventory.tsv`、`method_status.tsv`、`evaluation_manifest.json` | 三面板各域分母、可解析但超出模型 GO 轴的阳性、已评分覆盖、方法时间状态及源文件身份 |

Top-K 用同一任务轴排序。无评分配对弃权，主结果仍把这些已观察阳性计入分母。并列块采用均匀换序的期望命中数，同时给出最好和最坏落位的上下界。AP 在原分数上计算，每个正例只贡献其达到该排名时的精度，未打分正例保留在总召回分母。Fmax 用原 Fig. 2 的全域共享阈值网格 `score > t`（0–1，步长 0.001）和逐 GO 等权 mean-F1，作为随访标注条件下的描述性读数。Rare 界点使用原始训练全轴正计数的 Q1，折叠后以同义列的最大计数确定组别。逐 GO 评价背景是同面板内有观测直接阳性的蛋白。

结果解释使用“未来已观测注释的恢复率”。未观测配对仍为未知。按 `time_status` 登记各方法的权重、训练标注、数据库和辅助特征截止时间，未知项记 `unverified`，有证据晚于 T0 的方法记 `post_t0`。`t0_verified` 是记录者根据 `origin` 提供的声明。历史训练图已见的 weak 蛋白与真正的新蛋白应按训练暴露核对。程序验证序列和文件身份，跨方法训练标签暴露仍以服务器来源证据为准。

## 如标签产物缺失

先找历史冻结 `unified_manifest.json`、`labels/<task>/go_ids.txt`、`vocabulary_mapping.tsv`、`tables/full_dark_weak_cohort.tsv`。若已存在 unified，只用原 `scripts/build_dark_weak_eval_metadata.py --groups future` 重建 `eval_metadata_manifest.json`、`eval_split_ids` 和单独的 `unidata_with_dark_weak_eval.pkl`。传回当初的 2022 OBO、三域词表和历史训练元数据的真实路径。只有 unified 本身缺失时，才用 `scripts/build_dark_weak_unified.py` 和原构建配置恢复历史/随访对应关系、快照和证据过滤。默认先复用已有冻结文件；历史 197 蛋白等旧建库数字以本次 `panel_inventory.tsv` 核对。

## 核验范围

交付已用合成数据检查三域、三面板、五法导入与评估闭环，检查了蛋白/GO 列重排、别名、并列、弃权、共同评分轴、缺方法、错序列与哈希不匹配。完整分数上的 AP 与 scikit-learn 对照通过，并沿用既有 β=1 内核。LATENCE 与 MZSGO 的原生 CLI 和 manifest 对接在替身程序上验收。COSMOS 提取的节点与标签和归档采样器做了 CPU 一致性检查。服务器 checkpoint、ESM/结构特征和随访真值接入后才能取得真实五法 Dark–Weak 指标。
