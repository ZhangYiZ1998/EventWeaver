# MARDM：怎么跑

*[English version: MARDM_PIPELINE.md](MARDM_PIPELINE.md)*

入口速查。MARDM 是对照线，不是论文正文报数字的 baseline，所以这份文档刻意写得简略：跑什么、
按什么顺序跑、每步产物落在哪。相对原仓库改了什么见
[`../upstream/PROVENANCE.md`](../upstream/PROVENANCE.md)。

## 目录里有什么

- `upstream/` —— [MARDM](https://github.com/neu-vi/MARDM)（CVPR 2025）的核心代码快照。
- `motionlab_adapters/` —— 本文的适配层。它把 MARDM 的生成结果转成本仓库统一的 `rotroot135`
  NPZ 契约：`{sample_key: float32[T, 135]}`，132 维为 22 关节的 rot6d，后 3 维是相对第 0 帧的
  root 位置。所有模型都走这同一个契约进评测。

**不发布任何 MARDM 权重。** 论文正文没有把 MARDM 列为实测 baseline，因此没有冻结官方
checkpoint（见 [`../../CHECKPOINTS.md`](../../CHECKPOINTS.md) 的 coverage note）。所以下面第 1
步不是可选的。

## 1. 训练

MARDM 走本仓库自己的 `motionlab/train.py`；配置用 CUSTOM138 那一套，与 rfmotion 的配置只差
`model.model_type` 和模块块，保证两条线直接可比。

```bash
cd motionlab
python -u train.py --cfg configs/config_mardm_custom138_ae_stage1_2gpu.yaml               # 第一阶段：autoencoder
python -u train.py --cfg configs/config_mardm_custom138_text_baseline_2gpu.yaml            # ① event baseline
python -u train.py --cfg configs/config_mardm_custom138_text_fullseq_randsample_2gpu.yaml  # ③ fullseq baseline
```

## 2. 生成与导出

以下都在 `mardm/motionlab_adapters/` 下，写出的都是共享 NPZ 契约。每个都接
`--experiment-dir` 与 `--checkpoint`；`export_mardm_testset_eval_npz.py` 另外接
`--config` / `--config-assets`——clone 下来需要它，因为合并后的 config 快照只在就地训练过的
run 里才有。

| 实验 | ① event baseline | ③ fullseq baseline |
|---|---|---|
| EXP1 event 级 | `export_mardm_event_testset_eval_npz.py` | —— |
| EXP2 长文本 | `infer_mardm_freetext_chain_batch.py` | `export_mardm_fullseq_testset_eval_npz.py` |
| EXP3 并行事件 | `export_mardm_parallel_eventchain_npz.py` | `export_mardm_parallel_val_npz.py` |
| EXP4 长文本编辑 | `export_mardm_edit_ec_npz.py` | `export_mardm_edit_fs_npz.py` |

`export_mardm_testset_eval_npz.py` 是上面这些的通用版切分导出器；
`mardm_decode_pipeline.py` 与 `infer_mardm_examples.py` 是它们底下的共享库——它们用的是与第一方
路径完全相同的时域平滑与 RootMotionPredictorV3 重建，这才是"输出可比"而不只是"形状相同"的原因。

## 3. 评测

这一步没有任何 MARDM 特有的东西。NPZ 出来之后，走的就是根 [`README.md`](../../README.md)
第 7 步列出的那批入口：judge 与 part-match 走 `common/judge_model/`，FID/MMDist/R@ 走
`datasets/event138_eval_pkg/` 或 `datasets/eval138_bundle/`。复现任何数字之前先读那一节——评测
常数是固定的，不得修改。

这一侧只有一个聚合脚本 `aggregate_mardm_oldmetrics_runs.py`：把
`datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py` 逐 run 写出的 JSON 聚合成跨 run 均值。

## 环境

`PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets`，与
[`../../TRAINING_COMMANDS.md`](../../TRAINING_COMMANDS.md) 一致。MARDM 不需要额外的路径项，
适配层自己解决 import。

上面点名的每个入口，在干净 clone + 该 PYTHONPATH 下都能正常响应 `--help`。
