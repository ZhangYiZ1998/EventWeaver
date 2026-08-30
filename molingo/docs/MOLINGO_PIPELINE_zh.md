# MoLingo：怎么跑

*[English version: MOLINGO_PIPELINE.md](MOLINGO_PIPELINE.md)*

入口速查。架构、数据契约和背后的迁移决策请看
[`MOLINGO_INTERFACE_AND_MIGRATION_zh.md`](MOLINGO_INTERFACE_AND_MIGRATION_zh.md)——本文只回答
"跑什么、按什么顺序跑"。相对原仓库改了什么见
[`../upstream/MODIFICATIONS.md`](../upstream/MODIFICATIONS.md)。

## 目录里有什么

- `upstream/` —— [MoLingo](https://github.com/hynann/molingo)（CVPR 2026）的核心代码快照，
  外加本文在 `upstream/mogen/` 下新增的推理入口（`MODIFICATIONS.md` 里列为"作者新增"）。
- `motionlab_adapters/` —— 与本仓库对接的两件：`molingo_decode_pipeline.py`
  （MoLingo 特征经共享重建路径转成 `rotroot135`）与 `eval_molingo_exp3_demo20.py`
  （EXP3 demo20 评测，走的是与第一方流程同一条 `eval_parallel_core` judge 路径）。

**不发布任何 MoLingo 权重** —— 原因与 MARDM 相同，见
[`../../CHECKPOINTS.md`](../../CHECKPOINTS.md) 的 coverage note。必须先自行重训。

## 1. 训练

MoLingo 是两阶段：先训动作自编码器（SAE/VAE），再在它的 latent 上训生成模型。两个训练器都是
上游自带的，从 `molingo/upstream/` 里跑；训练入口与各超参的位置见
[`MOLINGO_INTERFACE_AND_MIGRATION_zh.md`](MOLINGO_INTERFACE_AND_MIGRATION_zh.md) 的 §1.2 与 §1.4。

## 2. 生成

`molingo/upstream/mogen/` 下的 8 个批量推理脚本按支路划分：带 `infer_molingo_event_*` 的驱动
① event 模型，不带 `event` 的驱动 ③ fullseq 模型。它们写出的都是共享 `rotroot135` NPZ 契约。

| 实验 | ① event 模型 | ③ fullseq 模型 |
|---|---|---|
| EXP1 event 级 | —— | `infer_molingo_exp1_batch.py` |
| EXP2 长文本 | `infer_molingo_event_exp2_chain_batch.py` | `infer_molingo_exp2_batch.py` |
| EXP3 并行事件 | `infer_molingo_event_exp3_parallel_batch.py` | `infer_molingo_exp3_parallel_batch.py` |
| EXP4 长文本编辑 | `infer_molingo_event_exp4_edit_batch.py` | `infer_molingo_exp4_edit_batch.py` |

`infer_molingo_event_exp4_edit_batch_framectx8.py` 是 EXP4 的一个消融（加宽边界上下文），
**不是**论文报告的配置。

## 3. 评测

与其他模型一样：NPZ 走根 [`README.md`](../../README.md) 第 7 步列的那批入口。MoLingo 侧唯一的
评测脚本是 `motionlab_adapters/eval_molingo_exp3_demo20.py`，对应第一方的
`common/event_processing/trainfile/tools/eval_parallel_18pairs.py`，共用同一条 judge 路径。

本文实测到的结果记录在
[`MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706_zh.md`](MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706_zh.md)
以及同目录下两份 `event_level_eval_molingo_*_exp1_10runs.md`。

## 环境

MoLingo 有自己独立的环境（见根 README 第 1 步——三个环境相互独立）。除
`PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets` 之外，`mogen.*` 的 import 还需要
`<repo_root>/molingo/upstream` 在路径上；上面那 8 个推理脚本会自己插入这一项，而
`eval_mogen.py` 这类未改动的上游文件不会——跑它们要么 cd 进 `molingo/upstream/`，要么显式加上
这个路径项。`eval_mogen.py` 还依赖只存在于 MoLingo 环境里的上游依赖（如 `orjson`），本仓库的
环境里没有。

上面 8 个推理入口加上 `generate_molingo.py`，在干净 clone + 共享 PYTHONPATH 下都能正常响应
`--help`。
