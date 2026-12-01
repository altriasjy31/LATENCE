# MZSGO 预训练权重部署与 LATENCE v096 独测

将压缩包解压到上次完成 Macro 评估的 LATENCE 项目根目录。Python 入口在 `notebooks/`。第一步只需运行资源检查；完成单蛋白验证后再启动独测。

## 1. 定位已下载资源

以下命令在 Linux 服务器的 Bash 中运行。先确认已有文件的位置。

```bash
find /home/dataset-assist-0/datafile \( -type f -o -type l \) \
  \( -name 'MZSGO_ai_bundle.zip' -o -name 'embeddings_cache.zip' \
     -o -path '*/ckpt/cafa5/MZSGO/*.pt' -o -name 'domain_embeddings_qwen_4b.pkl' \
     -o -name 'go_2023_01_01.obo' -o -name 'esm2_t33_650M_UR50D*.pt' \
     -o -path '*Qwen3-Embedding-4B*/config.json' \) \
  -print > mzsgo_assets.txt
cat mzsgo_assets.txt
```

标准仓库根目录包含 `predict.py`、`model.py`、`utils/` 和 `predict_example/`。如果已下载完整仓库，直接使用它。若只有阅读包和数据，可使用解压后含 `code/` 和 `examples/` 的目录，并通过下方参数指定外部资源。分类头缺失时，可从作者仓库取回相同源码版本及三份权重：

```bash
# 仅在需要补充官方仓库时运行，新目录名可自行指定。
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/toxic-byte/MZSGO.git MZSGO-official
GIT_LFS_SKIP_SMUDGE=1 git -C MZSGO-official checkout c3184146614c917982e4f50a9b2226d680d2c8ec
```

如果还要跑作者 CAFA5 测试，而且手头没有实体训练序列文件，在安装 Git LFS 后执行 `git -C MZSGO-official lfs pull --include="data/sequence/cafa5_train_in_swissprot.txt"`。以上提交的 `.gitattributes` 将该训练文件交由 LFS 管理。

作者另行发布 `embeddings_cache.zip`。如果下载的是这个压缩包，先用 `unzip -Z1 /实际路径/embeddings_cache.zip | head -30` 查看内层目录，再解压到一个新目录。找到 `domain/domain_embeddings_qwen_4b.pkl` 后，将 `CACHE` 指向包含 `domain/` 的那一级。这样无须复制整套缓存。

| 变量 | 内容 |
|---|---|
| `MZ` | 作者仓库根目录，或本次阅读包的解压目录 |
| `DATA` | 包含 `go_2023_01_01.obo` 的作者数据目录 |
| `HEADS` | 同时包含 `biological_process.pt`、`molecular_function.pt`、`cellular_component.pt` 的目录 |
| `CACHE` | 含 `domain/domain_embeddings_qwen_4b.pkl` 的缓存目录 |
| `QWEN` | 含配置、tokenizer 和权重分片的本地 `Qwen/Qwen3-Embedding-4B` 模型目录。附件配置记录的 revision 为 `5cf2132abc99cad020ac570b19d031efec650f2b` |
| `ESM` | 完整的 `esm2_t33_650M_UR50D.pt` 文件路径，同目录还需 `esm2_t33_650M_UR50D-contact-regression.pt` |

```bash
# 在 LATENCE 项目根目录，按实际位置填写。DATA、HEADS、CACHE 可位于不同磁盘。
MZ=/实际路径/MZSGO
DATA="$MZ/data"
HEADS="$MZ/ckpt/cafa5/MZSGO"
CACHE="$DATA/embeddings_cache"
QWEN=/实际路径/Qwen3-Embedding-4B快照目录
ESM=/实际路径/esm2_t33_650M_UR50D.pt

MZ_ARGS=(--repo "$MZ" --data-dir "$DATA" --model-dir "$HEADS" --cache-dir "$CACHE"
         --qwen-dir "$QWEN" --esm-checkpoint "$ESM")
python notebooks/deploy_mzsgo.py check "${MZ_ARGS[@]}"
```

检查本身只依赖标准库。首次盘点、尚未定位语言模型时，可以先只传 `--repo` 及已知的数据目录。`AUTO` 表示留给加载器解析；在离线服务器上，建议最终显式给出两个编码器的位置。已有 CAFA5 测试蛋白的预计算特征不能按行移用到 LATENCE 独测。

## 2. 推理环境与原生示例

下列组合参照附件依赖文件。已有兼容 GPU 环境可直接做导入验证；新环境示例采用 Python 3.12 和 CUDA 12.8 对应的 PyTorch wheel，需与服务器驱动兼容。

```bash
conda create -n mzsgo-v096 python=3.12 -y
conda activate mzsgo-v096
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install fair-esm==2.0.0 transformers==4.57.1 numpy==2.3.4 \
  pandas==2.3.2 scipy==1.16.1 scikit-learn==1.6.1 tqdm==4.67.0
python -c "import torch, esm; from transformers import AutoModel, AutoTokenizer; assert torch.cuda.is_available(); assert hasattr(esm.pretrained,'esm2_t33_650M_UR50D'); print(torch.__version__, torch.cuda.get_device_name(0))"
python notebooks/deploy_mzsgo.py smoke "${MZ_ARGS[@]}" \
  --output outputs/latence_nbs_eval/mzsgo_smoke_cc.json
```

原始依赖清单含作者机器的 `file://` 路径。代码使用 `fair-esm` 提供的 `esm.pretrained`。单例走作者 `predict.py`，用其 FASTA 和域注释读取本地特征，以阈值零获取 Q8TBH0 对 GO:0005737 的概率。检查程序要求真实的非零域向量、有限的合法分数、正确的行列和没有逐蛋白错误。随包 `predictions.json` 记录此项为 **0.5358213782**；程序打印差值供比较。示例生成环境未完整记录，复现时保留实际输出。重复执行请另选一个新输出文件名。

离线节点缺编码器时，可在联网节点准备相同 Qwen revision 的快照并传到服务器。ESM 的两个文件通常位于 Torch Hub 的 `hub/checkpoints/`。仅在需要补齐时执行：

```bash
# 在联网节点的推理环境运行；两个命令打印/使用的目录随后可复制到服务器。
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-Embedding-4B', revision='5cf2132abc99cad020ac570b19d031efec650f2b', local_dir='Qwen3-Embedding-4B'))"
python -c "import torch, esm; esm.pretrained.esm2_t33_650M_UR50D(); print(torch.hub.get_dir() + '/checkpoints')"
```

## 3. 在 LATENCE v096 固定测试轴上导出

切回 LATENCE 项目根目录。此前项目内的 `scripts/nbs/export_mzsgo_unseen_scores.py` 提供特征计算和逐块打分函数，新入口复用这些函数，使用 v096 独立测试集的蛋白和 GO 列。包内附原项目的同一份辅助脚本，首次部署用 `unzip -n` 即可仅补齐缺失文件。还需上次 Macro 评估用过的 `notebooks/evaluate_engine_v096.py` 和共享 `evaluation_report_v096.py`。导出前程序把分类头与已核对的作者 Git 对象比对，能识别将另一域权重改名后误用的情况；内容与发行版不同的权重会标记为待核实。

将 `OBO` 指向**为此次 LATENCE 独立测试选定的冻结本体**；文件的版本和哈希会随结果记录。原生示例用作者的 2023 OBO。作者 zero 模式的 2025-10-10 OBO 属于另一实验设置。

```bash
OBO=/实际路径/LATENCE本次独测使用的冻结本体.obo
BASE=(--repo-dir "$MZ" --go-obo "$OBO"
      --domain-embeddings "$CACHE/domain/domain_embeddings_qwen_4b.pkl"
      --nlp-model "$QWEN" --esm-checkpoint "$ESM")
FEATURES=()
# 若 ind_test 元数据没有原始序列或 IPR，按实际情况取消下一行注释。
# FEATURES=(--protein-table /实际路径/冻结蛋白特征表.pkl)

# 先核对 MF 的蛋白、GO 和 IPR 覆盖，此步不做模型前向。
python notebooks/export_mzsgo_v096.py --task mf --checkpoint "$HEADS/molecular_function.pt" \
  "${BASE[@]}" "${FEATURES[@]}" --check-inputs
```

特征表可使用包含 `proteins`、`sequences`、`interpros` 的冻结 DataFrame，允许覆盖三域的蛋白并集，程序按当前域 ID 提取。另一种输入是每域各自的 `--fasta` 和按 benchmark ID 键控的 `--domain-tsv`，后者每行为 `protein_id<TAB>IPR000001;IPR000002`，已知无命中的蛋白保留一条显式空记录。若使用这种方式，在下面循环中按 `$t` 设置相应的 `FEATURES`。LATENCE 常见形如 `AQP2_PLAFO` 的 entry name，作者域表常用 accession；需要已核验的映射和相应冻结时点的蛋白域记录才能复用。真实序列和 IPR 所属时点需从数据来源确认。

```bash
# 三域均可用同一特征表，或均从各自 ind_test 字段取特征时执行。
(
  set -e
  for t in mf bp cc; do
    case "$t" in
      mf) head=molecular_function ;;
      bp) head=biological_process ;;
      cc) head=cellular_component ;;
    esac
    python notebooks/export_mzsgo_v096.py --task "$t" --checkpoint "$HEADS/$head.pt" \
      "${BASE[@]}" "${FEATURES[@]}"
  done
  python notebooks/evaluate_mzsgo_v096.py --task all
)
```

默认导出 `outputs/latence_nbs_eval/mzsgo_v096_exports/{bp,mf,cc}/`，包含 `probabilities.npy`、两条 ID 轴、GO 可评分掩码、覆盖明细和来源清单。正式评估采用作者测试路径对应的 GO 文本形式和分块方式，序列上限 2,048 aa；原生 FASTA 示例使用作者 `predict.py` 的文本编码设置。三域预期形状分别为 BP 1,800 × 21,312、MF 1,275 × 7,038、CC 1,479 × 2,903。可评分列保留 sigmoid 原始概率，未进行额外传播。冻结 OBO 无法提供有效文本的列在固定词表比较中补零，并单独记录覆盖原因。重新评估直接复用已导出矩阵。

三域完成后读取 `outputs/latence_nbs_eval/mzsgo_macro_v096/mzsgo_metrics.tsv`。沿用 v096 的 Macro-AP、共享阈值 Macro-Fmax、Protein-Fmax、Micro-AP 和频率分组。某个域先完成时，可以先用 `--task mf` 等单域参数复评。作者 CAFA5 训练蛋白和 LATENCE 测试蛋白的重叠，以及训练标签和历史时间边界，仍须另行核验；这一步决定论文可以作出的外部训练集独立性及零样本声明。

## 4. 若要另外核对作者 CAFA5 自测

进入**完整作者仓库根目录**，使 `data/`、`data/embeddings_cache/` 和 `ckpt/` 位于作者配置预期的位置，Qwen 在本机 HF 缓存中或已正确设置 `utils/config.py` 的 `qwen_4b` 分支 `nlp_path`。确保相应的训练集、测试集文件都已完整解压。作者两个命令为：

```bash
python test.py --run_mode full --onto mf
python test.py --run_mode zero --onto mf
```

作者的 `test_results/MZSGO_full.txt` 记录 MF 的原始 Avg Fmax 为 0.7611、AUPR 为 0.7337。它的标签集合取决于作者的 train/test 文件和 OBO，原生 AUPR 用梯形积分，与 v096 的逐 GO 非插值 Macro-AP 口径不同。核对日志中是否实际载入指定 checkpoint 并写出了该域指标；缺分类头时原脚本可能跳过该域。

当对应 ESM 或 GO 文本缓存未命中，附件源码中有两处可定位的问题。在用于复现的源码副本中，`test.py` 内应写 `nlp_model, nlp_tokenizer = load_nlp_model(config)`，使返回值与函数声明一致。`utils/esm_embed.py` 的 `precompute_esm_embeddings()` 内，在 `batch_converter = tokenizer.get_batch_converter()` 前加入 `model, tokenizer, num_layers = _esm_model, _esm_tokenizer, _esm_num_layers`，沿用 `main_test()` 预先加载的 ESM 对象。这两处仅涉及作者自测的缓存重算路径。

[MZSGO 论文](https://doi.org/10.1093/bioinformatics/btag168) · [作者代码与预计算特征下载入口](https://github.com/toxic-byte/MZSGO) · [Qwen 源码所指快照](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b) · [PyTorch 历史版本安装命令](https://pytorch.org/get-started/previous-versions/)
