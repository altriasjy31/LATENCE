# LATENCE v096 在 MF、CC 上从头训练

在当前运行 BP v096 的 LATENCE 工程根目录解压。沿用运行 BP 的 Python 环境。

```bash
unzip -o LATENCE_v096_MF_CC_auto_r2.zip
bash scripts/nbs/start_v096_aspect.sh mf 1
```

这里的 1 是物理 GPU 编号。MF 的训练输出写入 `outputs/latence_nbs_experiments/v096/mf_esm_penultimate_single12800_scratch/`。BP 完成、物理 GPU 0 空闲后，启动 CC。

```bash
bash scripts/nbs/start_v096_aspect.sh cc 0
```

## 启动时如何选择输入

- 训练设置取自 BP v096 实跑的 `resolved_config.json`。两个任务均从头训练 Stage 2，沿用 BP 的批量大小、学习率曲线、轮数、采样、损失和模型结构。
- 元数据、训练与独测 MSA 索引、PPI 原表、GO 本体、全本体 BoxSquaredEL 几何及关系、原始 ESM-2-3B 缓存沿用 BP 的来源。每个任务按自己的蛋白 ID 和 GO 列序读取。
- Stage 1 decoder、GO 词表、专家概率和任务图按任务命名推导。已有完整且匹配的目标数据可直接复用。缺失的任务产物从原始输入构建。冻结的蛋白节点表示分别由 MFO 或 CCO 分类头导出，取最终 Linear 的输入。
- 两个任务各自重算或复用本任务的监督数据和阈值。独测只在自己的 GO 空间评分。

默认 BP 参考位置是 `outputs/latence_nbs_experiments/v096/esm_penultimate_single12800_scratch/resolved_config.json`。若 BP 工作目录曾改名，可用 `V096_REFERENCE_CONFIG` 指定实际文件。

若日志报告存在多个 Stage 1 候选，或同轮权重放在自定义目录，指定这一项后重跑即可。例如将下行路径改为实际 MF decoder 文件。CC 对应变量为 `CC_STAGE1`。

```bash
MF_STAGE1=/path/to/weak_detr_decoder_epoch100.pt bash scripts/nbs/start_v096_aspect.sh mf 1
```

若 MF 已写出检查点且中断，使用该任务的续训入口。

```bash
python scripts/nbs/run_nbs_v096_aspect.py resume --task mf --gpu 1
```

如果启动日志提示独测导出已推迟，训练可继续。之后准备好独测输入时，在空闲卡上执行以下命令即可补齐，再评估已保存的检查点。下面以 MF 第 25 轮为例。

```bash
bash scripts/nbs/start_v096_aspect.sh mf 1 --prepare-eval
python scripts/nbs/run_nbs_v096_aspect.py evaluate --task mf --gpu 1 --epoch 25
```
