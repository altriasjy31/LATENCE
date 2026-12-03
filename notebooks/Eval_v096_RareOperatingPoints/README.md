# LATENCE v096 · Rare GO 的阈值与检索

本包在冻结 Ind GO22 测试集上比较三个问题：逐 GO 排序能把多少已知阳性排进短名单、降低分数阈值能找回多少阳性，以及偏重精确率时应如何解读 Macro-Fβ。Fig. 2 主表沿用全域 Macro-AP、全域 Macro-Fmax 和 Rare Macro-Fmax。这里的读数用于阈值诊断及补充比较。程序只读已有预测与参考标签。

## 已有 BP 数据

`measured_bp/rare_threshold_check.tsv` 和 `rare_recall_at_precision.tsv` 来自四种方法的完整服务器曲线（0 到 1，间隔 0.001）。`measured_bp/bp_rare_small_beta_fixed.tsv` 是从同次归档逐 GO 数据复原的 β=0.1、0.25 固定工作点读数。原服务器只扫描过 β=0.5、1、2。固定点表区分每种方法自己的全域 F1 最优 t 与 Rare F1 最优 t，复原新 β 时始终沿用所选的旧 t。这两个阈值都由原测试集定义。

原表记录了每个 GO 在上述 t 的 F1、阳性数和候选数。脚本枚举非零 F1 可对应的整数 TP 与预测数，以该 t 记录的宏 P、R、F0.5、F1、F2 复核；无 TP 的 GO 对这些宏均值均贡献零。只在非零贡献的联合取值唯一时输出新 β 分数。LATENCE 的两个工作点分别有 1,440 组待核取值，各仅一组符合。该恢复器限定为原上传 BP ZIP，输入哈希和结果来源附在输出表。

## 在服务器运行

在 latence-project 根目录执行。只需本 ZIP 和服务器已有预测，沿用原实验 Python 3.10+ 与 NumPy 环境。

```bash
unzip -n LATENCE_v096_rare_operating_points.zip
D=notebooks/Eval_v096_RareOperatingPoints
python -u "$D/run.py" --task bp --methods LATENCE InterLabelGO ENGINE MZSGO
```

用 `--task mf`、`--task cc` 或 `--task all` 比较其他分支。可沿用原有 `--project-root`、`--data-root`、`--reference-dir` 及各方法路径参数，也可用 `--aligned-npy`、`--aligned-proteins`、`--aligned-go` 加入完整独测分数与匹配双轴的方法。这里的比较使用 `full_fixed` 标签与候选；COSMOS 专属 few-shot 配对协议保留在上一版独立报告中。每次运行在工程的 `outputs/latence_nbs_eval/rare_operating_points_v096/run_*` 写新目录。`status.tsv` 标出缺失或不一致的输入，`run.json` 记录实际输入、分桶与哈希。

Rare 按所有训练支持大于零的固定 GO 计算各域训练 Q25，以训练支持 ≤Q25 且有测试阳性的 GO 为分母。BP 是 1–3，MF 是 1–2，CC 是 1–3。BP 在 1,800 个蛋白上评估 219 个 Rare GO，其中 171 个只有一个测试阳性。Fig. 3 的训练 1–5 组继续由原评估程序输出。

| 文件 | 读数 |
|---|---|
| `rare_beta_peaks.tsv` | β=0.1、0.25、0.5、1、2 的 Rare Macro-Fβ 峰值、峰值 t、宏 P/R，分别在原 0.001 网格及所有不同 Rare 分数上扫描 |
| `rare_fixed_thresholds.tsv` | 所有 β 在同一组固定 t 的 Rare Macro-Fβ 及宏 P/R，可直接比较默认 0.5 和小阈值 |
| `rare_recall_at_precision.tsv` | 共同宏精确率下限 5%、10%、20% 时的最大宏召回和实际 P/t；分别提供旧网格与完整原始分数上的值。达不到门槛写 NA |
| `rare_topk.tsv` | 每个 Rare GO 在所有测试蛋白中选前 K 个，计算其阳性被找回的比例和入选者中的阳性比例，再对 GO 等权平均。默认 K=10，同时给同一候选集的均匀随机参照 |

阈值判定沿用严格 `score > t`。同一方法、同一域的所有 Rare GO 共用一个 t。精扫包含 0、1 和所有可评 Rare GO 上不同的实际分数，每组同分者一起进出；这样可区分 (0,0.001) 内的预测。报告选首次达到峰值的阈值，数值舍入精度内的并列取最早 t。新峰值仍是测试集描述性结果。用于新蛋白的决策阈值需要在独立验证集选择、锁定后在测试集评估。操作阈值高低本身不衡量校准程度。

宏 P/R 均把未产生调用的可评 GO 记为零，每个 GO 的权重相同。10% 的宏精确率下限属于逐 GO 平均意义；把所有蛋白–GO 边合在一起计算命中比例是另一种口径。5/10/20% 同时回报，供探索后在下一队列原样验证。固定预算检索对第 K 名并列按均匀打破并列的期望命中计分，K 以实际候选数为上限。全等分数方法等于此随机参照。K=10 在 BP 下的随机期望 Macro-Recall 为 10/1800=0.5556%。

需要其他 β 和额外工作点时可显式设置。例如下面的 BP 命令加入 LATENCE 和 MZSGO 原报告的全域/Rare F1 阈值，以原始分数交叉核对归档恢复值。

```bash
python -u "$D/run.py" --task bp --betas .1 .25 .5 1 2 --k 10 \
  --fixed-thresholds .592 .576 .232 .043 .012 .010 .5 .1 .001 .0001 0
```

用原服务器 ZIP 重建随包汇总：

```bash
python "$D/read_report.py" --zip rare_beta_v096.zip --out bp_threshold_check
python "$D/recover_fixed.py" --archive rare_beta_v096.zip --out bp_threshold_check/bp_rare_small_beta_fixed.tsv
```
