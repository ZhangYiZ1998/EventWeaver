# 训练/推理命令速查

*[English version: TRAINING_COMMANDS.md](TRAINING_COMMANDS.md)*

对应论文 Appendix B.2 要求（"生成模型/root predictor/judge 的 config 文件及训练/推理命令"）。
本仓库不发布 SLURM 提交脚本（见根目录 `README.md` 说明，高度绑定作者集群环境），
但下方给出每个正式组件对应的 **python 入口 + 完整命令行参数**，使用者可据此自行编写
适配自己集群的提交脚本。所有命令默认在 `motionlab/` 目录下执行。

## 环境准备

```bash
conda activate <你的环境名>   # 依赖见各子目录 environment.yml / requirements.txt
export PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets:${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
cd <repo_root>/motionlab
```

## 1. 基础生成器训练（§3.5，MotionLab 本文方法）

### Event Baseline①

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_text_baseline_2gpu.yaml
```

对应 checkpoint：`event_epoch=194.ckpt`（哈希见 `CHECKPOINTS.md`）。

### FullSeq Baseline③

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_text_fullseq_randsample_2gpu.yaml
```

对应 checkpoint：`fullseq_epoch=844.ckpt`（哈希见 `CHECKPOINTS.md`）。

两者共用同一个 `train.py` 入口，仅 config 里的 `DATASET` 段不同（event-level clip vs 整段
caption），详见两份 config 文件本身。

## 2. EXP5 新动词 LoRA 适应（§3.6.5，论文正文尚未冻结结果，仅供参考）

Stage1（held-out 10 动词的 backbone，从零训练）：

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_s1_excl10_2gpu.yaml
```

Stage2（单动词 LoRA，逐动词跑，`--verbs` 可传逗号分隔的动词组）：

```bash
python -u train_stage2_verb_lora.py \
  --cfg configs/config_rfmotion_custom138_s2_excl10_lora.yaml \
  --stage1_ckpt <Stage1 checkpoint路径> \
  --verbs <verb1,verb2,...> \
  --claim_one --claim_loop --force_retrain \
  --log_dir <输出目录> \
  --lora_rank 16 --lora_scale 1.0 --stage2_lr 5e-5
```

`--claim_one --claim_loop` 是多worker并行claim不同动词的协调机制，单worker串行跑可以省略。

## 3. 应用侧脚本（训练代码不在本次发布范围内，见下方说明）

以下组件本仓库**只提供应用/推理侧代码 + 正式 checkpoint（`CHECKPOINTS.md`）**，不包含训练脚本：

| 组件 | 应用侧入口 | 训练代码说明 |
|---|---|---|
| RootMotionPredictorV3 | `motionlab/infer_custom138_examples.py:load_root_predictor_v3()`（被绝大多数 export/生成脚本调用） | 训练脚本本身不发布，checkpoint 已提供且已核对哈希 |
| 总时长预测器 (text→total duration) | `common/event_processing/models/text_total_dura_predictor.py` + `infer_text_total_dura_predictor.py`，被`infer_custom138_freetext_chain_batch.py`（EXP2 Event Baseline Chain）消费 | 训练脚本本身不发布 |
| Part-aware Judge (§3.4) | `common/judge_model/`，被全部 A/P/J 指标计算共用 | 两阶段训练流程当前不在本地，将由作者后续单独提供并补充到本文档 |
| 传统全局指标 Evaluator (§4.1.1) | `datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py` / `eval_ab_chain_event138.py` | 按设计只提供 checkpoint + 调用脚本，不提供训练代码 |
| 单侧腿侧别 head (§4.1.5.3) | `common/event_processing/trainfile/tools/leg_laterality_official_standard.py`，被 judge 应用于 kick/hop/jump 的 P 判定 | 训练脚本不发布（附属于用户研究范围一并排除，见 `.gitignore`） |

## 4. Event 时长分配器（训练代码已发布，不属于上表"训练脚本不发布"范围）

`event_sequence_plan.py`（`common/event_processing/event_sequence_plan.py`）在总时长预测器的基础上，
进一步把总时长分配到链中每个 event，是 EXP2 chain 生成实际调用的规划入口
（`infer_custom138_freetext_chain(_batch).py`、MARDM/MoLingo 对应 chain 脚本均复用同一份）。
其下层的单/多 event 时长分配模型训练代码本身已发布：

```bash
python -u common/event_processing/trainfile/train/train_event_dura_v2_predictor.py \
  --cfg common/event_processing/configs/archive_20260506/event_dura_v2_raw30.yaml
```

对应 checkpoint：`datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt`。

---

**推理/评测命令**参见各实验对应的 `.py` 文件顶部 docstring 或 `--help`（例如
`export_custom138_testset_eval_npz.py`、`infer_custom138_freetext_chain_batch.py`、
`gen_custom_parallel_demo.py`、`infer_edit_eventchain.py` / `infer_edit_fullseq.py`
分别对应 EXP1-4 的 Event Baseline / FullSeq Baseline 生成入口），本文档只覆盖训练命令。
