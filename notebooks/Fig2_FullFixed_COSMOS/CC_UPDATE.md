# 更新 Fig. 2 的 LATENCE CC 检查点

在已安装的 `LATENCE_v096_Fig2_FullFixed_COSMOS.zip` 上解压本更新包。以下命令使用同一个完整 CC 独测集和冻结 GO 词表，重算逐 GO AP、全域与 Rare Macro-AP，以及 β=1 的 1,001 点阈值曲线。

## 已经有预测 NPY

```bash
unzip -o LATENCE_v096_Fig2_CC_Update.zip
D=notebooks/Fig2_FullFixed_COSMOS
DATA=/home/dataset-assist-0/datafile/latence-dataset
WORK="$DATA/outputs/latence_nbs_experiments/v096/cc_esm_penultimate_single12800_scratch"
INPUT="$DATA/outputs/latence_nbs_eval/cc_shared_full_task_top512_v096"
STEP=4080  # 改成所选预测目录的实际 step
UPDATE="outputs/fig2_latence_cc_step${STEP}"

python -u "$D/evaluate_latence_cc.py" \
  --prediction-dir "$WORK/eval_step${STEP}/full" \
  --input-dir "$INPUT" --out "$UPDATE"

python -u "$D/plot_fig2.py" --latence-cc-report "$UPDATE" \
  --out "outputs/fig2_full_fixed_cc_step${STEP}"
```

第一条命令读取 `nbs_ind_test_prob.f32.npy` 和 `nbs_full_task_prediction_manifest.json`，核对预测哈希、输入 manifest、蛋白 ID 和冻结 GO 数据身份。它会打印 Macro-AP、Macro-Fmax、最佳阈值及 Rare Macro-AP。绘图输入记录实际 checkpoint step。只画 CC 可给绘图命令加 `--tasks cc`。

## 只有权重

先用项目中训练该 checkpoint 的 v096 源码导出全域分数，再运行上面的评估命令。输入目录需要是该模型对应的冻结独测缓存：

```bash
EPOCH=85  # 改成选定的已结束 epoch
python -u scripts/nbs/train_nbs_full_task_v096.py --stage export \
  --config "$WORK/resolved_config.json" --work-dir "$WORK" \
  --checkpoint "$WORK/nbs_epoch${EPOCH}.pt" --input-dir "$INPUT" --device cuda:0
```

按新生成的 `eval_step*/full` 目录里的 step 更新 `STEP`。评估阶段复用已导出的分数。三域重绘按此前的全域报告读取其他方法的数据。
