# LATENCE v096 · β 的留出集 Bootstrap

本实验用 LATENCE 的原生 v096 模型比较 β=0.1、0.25、0.5、1、2 所对应的阈值规则。各候选在相同数据、相同分桶和相同阈值网格上比较。β 是给精确率/召回率的评价偏好。分数阈值 t 是模型调用的边界。Fβ 的分母中，FP 的系数是 1，FN 的系数是 β²。β=0.1 明显偏向精确率。

## 先核查，再导出一次

在 `latence-project` 根目录执行。可先运行 `--inventory`，只核查各域冻结的 validation ID、训练角色交集及该域正式 checkpoint 路径。正式导出使用服务器原环境和原生推理代码，按各域当前 Fig. 2 使用的同一 checkpoint 推理，只读取已有数据和特征。一核 CPU 就能做后续 Bootstrap。

```bash
unzip -n LATENCE_v096_beta_bootstrap.zip
D=notebooks/Eval_v096_BetaBootstrap
for task in bp mf cc; do
  python "$D/export_holdout.py" --task "$task" --inventory
done
for task in bp mf cc; do
  python -u "$D/export_holdout.py" --task "$task" --device cuda:0
done
python -u "$D/bootstrap_beta.py" --task all --repeats 100
```

导出脚本尝试项目盘及原数据盘的正式工作目录，也可给该域显式传 `--work-dir`、`--config`、`--checkpoint`。输出默认在 `outputs/latence_nbs_eval/beta_holdout_v096/{bp,mf,cc}.npz`。原文件可重复用于重采样。正式模型权重哈希、GO 列顺序、训练支持计数、留出/训练 ID 与原冻结实验匹配才生成文件。若原 split 没有 validation ID，需要独立开发集或分折重新训练所得的 out-of-fold 分数。Stage 2 的 core holdout 只保证从该层训练角色留出，Stage 1 及 ESM 历史监督暴露仍可能存在，结论属于开发集的阈值敏感性。

## 一百次怎样比较

1. 每域各抽 100 次，按蛋白有放回抽取同样数量的单位。每次用抽到的蛋白及其重复次数做 t 扫描。同一轮从未抽中的蛋白作为 OOB，阈值直接沿用。若有同源簇，传 `--clusters-dir`，每域 TSV 含 `protein_id`、`cluster_id` 两列，整簇进出。
2. 每个 β 都在采样内找平均逐 GO Fβ 的峰，沿用 v096 的 `score > t`、0.001 的阈值网格和并列最早 t。All/Rare 分别选 t。Rare 的训练 Q25 固定，测试/开发集的 GO 数量不用于定义 Rare。
3. 同一轮的各 β 共用 OOB 分母。默认只有在该评估侧至少一个阳性的 GO 才有定义，无调用的可评 GO 贡献 0。选阈值只使用 in-bag 侧有阳性的 GO。表同时给两侧共有的 GO 数。如果 Rare 中测试阳性稀少，可再用 `--minimum-positive 2 --out NEW_DIR` 做敏感性分析。重复抽中同一蛋白不会增加该筛选所需的不同阳性蛋白数。
4. 比较同一批 split 的 OOB Macro-P、Macro-R、Macro-F1、相对 β=1 的百分点差和阈值波动。摘要的 2.5/97.5 百分位表示对重采样的敏感程度；各轮共享部分蛋白，百分位不作为独立重复实验的显著性检验。

## 确定用途后如何选候选

默认输出各候选的权衡，选择状态为 `no_use_case_target_set`。有实验验证精确率要求时，先固定门槛和适用范围，再给脚本供作选择。例如 `--precision-floor 30 --floor-pass-rate 80` 表示逐 GO 宏精确率至少 30%，且每域至少 80% 的 100 次 OOB 轮次达标。这里的 30% 与 80% 仅为配置示例，门槛应当来自研究目标。候选必须在每个请求域通过达标率检查。通过者按三域等权的召回比较，未达到精确率门槛的轮次在该规则下记零。若无候选通过，输出对应状态。默认 `--decision-scope rare` 用低频场景选择候选。若要替换全域指标，应在 `--decision-scope all` 的结果上检验该用途。一个 β 由三域共同决定，各域允许有不同 t。

- `bootstrap_draws.tsv` 记录每轮 t、OOB 宏 P/R/F1、GO 数及相对 β=1 的变化。
- `beta_summary.tsv` 汇总三域 All/Rare、五个 β 的均值、中位数、经验百分位和可选的精确率达标率。
- `locked_thresholds.tsv` 用完整开发集重算 β=1 和可选候选的 t。它供后续在新队列固定 t 验证。若报告 Macro-Fβ,max，应保持同一 β/阈值网格让全部方法分别取各自的峰值，并标明是描述性测试峰。
- `run.json` 记录输入摘要、设置和候选状态。回传它和 `beta_summary.tsv` 即可分析，无需上传权重和概率矩阵。

研究用途的总体约定仍可保留原 Fig. 2 全域 Macro-Fmax（β=1）。β=0.1 只有在明确的精确率优先用途、可接受的召回损失且结果稳定时，才适合写成该用途的候选。真实结论以服务器运行结果为准。
