# EventWeaver: Event-Structured Condition and Verification for Composable Text-to-Motion Generation — 代码发布

*[English version: README.md](README.md)*

本仓库配套论文《EventWeaver: Event-Structured Condition and Verification for Composable
Text-to-Motion Generation》，提供两模型对比实验的完整代码：**① event baseline**（本文提出的
event-level 分解式生成方法）、**③ fullseq baseline**（整段长文本一次生成的对照组），以及与
MARDM、MoLingo 两个第三方方法的对比实验代码。共用基础设施（motion 表示与归一化、
part-aware judge、event 提取与语义解析、跨模型评测脚本）见 `common/`。

> **匿名声明。** 本仓库是配合双盲评审论文的匿名发布版本。代码、文档与随附 checkpoint 中的
> 作者姓名、单位、致谢、基金信息以及作者自身的基础设施路径均已移除。请勿尝试反匿名化。
> 真实作者列表、引用条目与致谢将在评审结束后补回。

> 论文中曾探索但**已放弃、不参与正式结论**的 event-context 分支（早期第三个模型变体）已从
> 本仓库移除，相关训练/推理脚本不予发布。

## 目录结构

```
paper_code_release/
├── motionlab/       本文方法：① event baseline / ③ fullseq baseline
│                    模型结构、训练、推理、导出、评测脚本（SLURM 提交脚本因高度绑定作者
│                    集群环境未随仓库发布，各脚本对应的 python 入口见下方各模块说明）
├── mardm/
│   ├── upstream/            MARDM 原始仓库代码（第三方，见其自带 LICENSE）
│   └── motionlab_adapters/  本文为对接 MARDM 做对比实验编写的导出/推理/评测脚本
├── molingo/
│   ├── upstream/            MoLingo 原始仓库代码（第三方，见其自带 LICENSE，含已集成的推理脚本）
│   ├── motionlab_adapters/  本文为对接 MoLingo 做对比实验编写的脚本
│   └── docs/                MoLingo 专属实验记录
├── common/          三个项目共用的基础设施（本文作者编写）
│   ├── judge_model/         judge 判别模型架构（action/part-match 打分）
│   ├── data_utils/          motion 数据处理、归一化、SMPL 相关工具
│   ├── event_processing/    长文本 event 提取、语义解析、chain 生成核心逻辑
│   ├── exp_eval/            跨模型通用的实验评测/GT构建脚本（demo20 GT 构建、edit 实验评测等；
│   │                        操作各模型导出结果，不依赖具体模型，故与 motionlab/mardm/molingo
│   │                        下的模型专属生成脚本分开存放）
│   └── configs/             judge 等评测模型配置
├── datasets/        数据集目录（结构与 motionlab/configs/assets.yaml 中相对路径一致）
│   ├── event138_eval_pkg/   统一检索评测包（新版，judge/MMDist/R@ 评测器 + 脚本）
│   ├── eval138_bundle/      旧版检索评测包（部分历史流程仍依赖，功能与 event138_eval_pkg 有重叠但脚本不同）
│   │                        两者均要求自身位于 datasets/ 下一级（脚本内以 `__file__` 的父目录自动定位 DATASETS_ROOT），checkpoint 见下方下载说明
│   └── ...                  小型划分/统计文件已随仓库提供，大型特征缓存为软链接占位，见 datasets/README.md
└── docs/experiments/  论文实验补充材料：EXP1-5 完整方法/流程/结果记录
```

## 从零复现：完整步骤

以下步骤按依赖顺序排列，每步给出验证方法，可据此确认自己走到哪一步、是否走对。

### 步骤 0：克隆仓库

```bash
git clone <本仓库地址> paper_code_release
cd paper_code_release
```

### 步骤 1：环境搭建（三套独立环境）

三个模型代码库彼此独立、依赖不完全相同，**不要**共用一个环境。

| 模型 | 环境文件 | 创建方式 |
|---|---|---|
| motionlab（① ③，本文方法） | [`motionlab/requirements.txt`](motionlab/requirements.txt) | Python 3.10，CUDA 12.1。`conda create -n motionlab python=3.10 -y && conda activate motionlab && pip install -r motionlab/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121` |
| mardm | [`mardm/upstream/environment.yml`](mardm/upstream/environment.yml) | `conda env create -f mardm/upstream/environment.yml` |
| molingo | [`molingo/upstream/environment.yml`](molingo/upstream/environment.yml) | `conda env create -f molingo/upstream/environment.yml` |

`common/` 下的共用代码（judge、event 处理等）由 motionlab 环境导入运行；mardm/molingo 的
`motionlab_adapters/` 脚本同样在各自环境里运行，通过 `sys.path` 注入方式复用 `common/` 与
`motionlab/rfmotion/` 中的部分工具函数（无需额外安装，见各适配脚本顶部的 path 处理）。

`datasets/` 下的两个评测包设计为可独立使用，因此各自带有一份精简依赖清单——
[`datasets/eval138_bundle/requirements.txt`](datasets/eval138_bundle/requirements.txt) 与
[`datasets/event138_eval_pkg/requirements.txt`](datasets/event138_eval_pkg/requirements.txt)。
两者都是 motionlab 环境的子集，已装好 motionlab 环境的话无需额外安装。

**验证**：`python -c "import torch, pytorch_lightning, smplx, clip; print('ok')"`（motionlab 环境）
不报错即可。

### 步骤 2：外部数据（需自行下载，本仓库不重新分发）

1. **HumanML3D**：从 [官方仓库](https://github.com/EricGuo5513/HumanML3D) 下载并按其说明完成预处理（含原始 263 维特征提取），得到 `HumanML3D/{new_joint_vecs,texts,...}` 等标准产物。
2. **SMPL-X**：从 [官网](https://smpl-x.is.tue.mpg.de/) 注册下载 `SMPLX_NEUTRAL.npz`，放入 `common/judge_model/`（judge 的 part-aware 前向运动学依赖该模型，独立授权协议，不可重新分发）。

### 步骤 3：本文数据资产（CUSTOM138 特征 + event 标注 + checkpoint）

本文对 HumanML3D 重新提取了 138 维事件特征表示（22 关节 local 6D rotation + root 通道），并构建了
基于 74 个受支持动词、固定 split 的 event 边界标注库。它们都是训练/复现的必需输入，但在可分发性
上分为两类：

- **本文自行标注的部分**——event cache、CLIP 文本 bank、动作/事件字典——随 checkpoint 一并发布，
  请直接下载，不要自行重建。
- **运动特征缓存**源自 AMASS，任何人（包括我们）都无权再分发，必须在本地重新生成。生成后请
  与上述固定标注库配合使用：复现口径取决于这个标注库，而不取决于重新推导事件切分。

1. 按 [`datasets/README.md`](datasets/README.md) 中的表格，下载 event cache
   （`motion_event_cache_{train,val,test}.json` 等）、CLIP 文本编码 bank 与动作/事件字典，放到软链接
   指向的同名位置。（下载目录：
   https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx）随后按同一文件中的
   "重新生成两个运动缓存"一节重建运动缓存。
2. 下载正式 checkpoint（① ③ 生成器、judge、root predictor、两个传统 evaluator、单腿侧别 head），
   放到 [`CHECKPOINTS.md`](CHECKPOINTS.md) 表格中对应的"仓库内相对路径"。
   （下载目录：https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx）
3. **必须核对哈希**：

   ```bash
   sha256sum -c CHECKPOINTS.sha256
   ```

   哈希不匹配说明拿到的 checkpoint 版本与本文实验不一致，**不要**用于复现数值对比。

### 步骤 4：跑通一个最小验证（推荐先做，确认环境+数据配置正确）

先按 [`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md) "环境准备" 一节设置好 `PYTHONPATH` 并
`cd` 到 `motionlab/`，然后：

```bash
python export_custom138_testset_eval_npz.py \
  --experiment-dir experiments/rfmotion_seperate/custom138_text_baseline_2gpu \
  --config configs/config_rfmotion_custom138_text_baseline_2gpu.yaml \
  --checkpoint event_epoch=194.ckpt --prepend-subject "a person" --seed 42 --run-id 0
python ../common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py \
  --gen_roots experiments/rfmotion_seperate/custom138_text_baseline_2gpu
```

`--config` 指的是这个 checkpoint 当初训练用的实验 yaml。训练时还会往实验目录里写一份合并后的
`config_*.yaml` 快照，省略 `--config` 时各入口会回退去找它；clone 下来只有下载的权重、没有那份
快照，所以要显式传。所有生成/导出入口都接受同一对参数（`--config`，以及当 `assets.yaml` 不是
`motionlab/configs/` 里那份时用的 `--config-assets`）。

跑出的 A 分 / PM-found 应接近 [`docs/experiments/EXP1_event_generation.md`](docs/experiments/EXP1_event_generation.md)
§4.1 表格中 ① event baseline 一行的数值（单次 run 有随机波动，属正常）；若明显偏离，大概率是
checkpoint/数据版本不匹配，应先回到步骤 3 核对哈希。

### 步骤 5：复现全部实验（EXP1-5）

每个实验的完整方法、python 入口、命令行参数、以及本文实际跑出的全部数值（judge+part-match、
FID/MMDist/R@，10 run 均值±方差）见下表对应文档；训练命令另见 [`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md)。

| 实验 | 内容 | 文档 |
|---|---|---|
| EXP1 | event 级别纯生成（local text → event clip） | [EXP1_event_generation.md](docs/experiments/EXP1_event_generation.md) |
| EXP2 | 长文本 chain 生成（完整长文本 → 完整序列） | [EXP2_longtext_generation.md](docs/experiments/EXP2_longtext_generation.md) |
| EXP3 | 并行事件生成（上下半身并行受控生成，18对 + demo20 两套测试集） | [EXP3_parallel_events.md](docs/experiments/EXP3_parallel_events.md) |
| EXP4 | 长文本局部编辑 | [EXP4_longtext_edit.md](docs/experiments/EXP4_longtext_edit.md) |
| EXP5 | 新动词 LoRA 学习（论文正文尚未冻结，仅供参考） | [EXP5_newverb_lora.md](docs/experiments/EXP5_newverb_lora.md) |

### 步骤 6：MARDM / MoLingo 对比实验

`mardm/upstream/`、`molingo/upstream/` 为对应原始仓库的核心代码快照，各自 checkpoint 请参照其
原始仓库（[MARDM](https://github.com/neu-vi/MARDM)，CVPR 2025 / [MoLingo](https://github.com/hynann/molingo)，
CVPR 2026）获取。本文在 CUSTOM138 上重训的版本**不随本仓库发布**：论文正文当前未把 MARDM /
MoLingo 列为实测对比基线，因而没有为它们冻结官方 checkpoint，详见 [`CHECKPOINTS.md`](CHECKPOINTS.md)
的 "Coverage note"。若要跑通步骤 6，需自行用 `motionlab/configs/` 下的配置重训。
`motionlab_adapters/` 下的脚本（如
`export_mardm_testset_eval_npz.py`、`infer_mardm_freetext_chain_batch.py`）负责把各自生成结果
转换为统一的 rotroot135 NPZ 格式，之后走与 motionlab 相同的评测入口（步骤 7）。

两个模型各有一份简略的流程速查，按实验列出各自的入口：
[`mardm/docs/MARDM_PIPELINE_zh.md`](mardm/docs/MARDM_PIPELINE_zh.md) 与
[`molingo/docs/MOLINGO_PIPELINE_zh.md`](molingo/docs/MOLINGO_PIPELINE_zh.md)。

### 步骤 7：评测口径说明（复现数值前必读）

所有模型的生成结果统一通过 `datasets/event138_eval_pkg/scripts/`（或部分历史流程用到的
`datasets/eval138_bundle/scripts/`）评测：judge + part-match 走 `common/judge_model/`，
MMDist/R@ 走 event138_eval_pkg/eval138_bundle，保证跨模型可比。

论文正文的正式结论固定使用以下评测协议（脚本内已按此写死，**不应在复现时改动这些常数**，
否则数值将不可与论文表格对比）：

- **动作表示**：22 关节 local 6D rotation 为语义主体，flow model 在完整 138 维向量上训练，最终
  root 轨迹由 RootMotionPredictorV3 恢复并覆盖生成结果的 root 通道。
- **event 范围**：仅 74 个受支持动词、固定 train/val/test split；训练集允许镜像增强，验证/测试不镜像。
- **Judge 定位**：统一用 stage-2 consolidated judge checkpoint；部位激活阈值 **0.4**，最大 gap
  合并 **10 帧**，最短段 **10 帧**，启用 macro merge；核心段定位后向前/向后各扩展 **20 帧**。
- **Part match**：单手用 six-part 时间均值最大规则；双手/双腿用双侧峰值+非目标竞争条件；单腿仅
  在 `kick/hop/jump` 上用固定侧别 head。
- **长文本**：先解析 clean supported text events，再在生成的完整动作上重新定位每个 event；缺失
  窗口对 A 记 0、对 P 按 missing-as-zero 处理，并单独报告 coverage。

详细公式见论文正文第 5 节；各评测脚本的具体接口/参数见对应实验文档。

## 各模型如何运行（速查）

- **motionlab/**：训练 `train.py`（① baseline / ③ fullseq，靠 config 区分）/
  `train_stage2_verb_lora.py`（EXP5 LoRA）；推理见 `infer_custom138_*.py`；生成结果导出评测格式
  见 `export_*.py`；评测见 `eval_*.py`。完整方法与逐实验命令见 `docs/experiments/`。
- **mardm/**、**molingo/**：`upstream/` 内为原始训练/推理入口（如 `train_MARDM.py`、
  `generate_molingo.py`），`motionlab_adapters/` 内为本文用于产出可比较结果格式（rotroot135 NPZ）
  的适配脚本。
- **评测**：见上方步骤 7。
- **看动作（而非给动作打分）**：[`tools/README_zh.md`](tools/README_zh.md) 记录了批处理定性工具集
  ——动作渲染、mesh 对比 bundle、片段拼接与论文图脚本——它们共享同一套命令行契约
  （`--bank NAME=PATH`、唯一的 `--out-dir`、`--dry-run`、`--json`、成文退出码），
  [`tools/TOOLS.json`](tools/TOOLS.json) 是其机器可读索引。
  [`docs/qualitative_tools_zh.md`](docs/qualitative_tools_zh.md) 另外索引了交互式浏览器查看器，
  它们仍与产出它们的代码放在一起。
- **EXP2 链式生成流程图解**：[`motionlab/docs/freetext_chain_generation.md`](motionlab/docs/freetext_chain_generation.md)
  详细说明长文本 → event 规划 → 逐 chunk 链式生成 → 拼接的完整数据流。
- **为什么是 CUSTOM138 而不是 MotionLab 原版特征**：[`motionlab/CUSTOM138_RATIONALE.md`](motionlab/CUSTOM138_RATIONALE.md)
  给出 138D 逐帧特征的确切布局及其推导位置，说明本文未使用 MotionLab 原始数据管线与评测栈的原因，
  并描述端到端实际训练的内容（文本编码器、denoiser、flow 调度器与损失）以及 dataloader 的 batch 契约。

## 实验结果

完整的两模型 × 五实验方法、流程与结果数值见 [`docs/experiments/`](docs/experiments/README.md)。

## 已知限制

- 两个运动特征缓存（`single_motion/`、`single_motionnew/`，合计约 122GB）不随本仓库分发，也无法
  分发：它们是源自 AMASS 的 SMPL 运动数据，HumanML3D 官方同样因该分发条款而不提供运动数据。
  需要在本地重新生成，且两段转换中只有第二段以可运行脚本的形式发布——第一段依赖 AMASS 下载与
  我们无权再分发的 SMPL 模型文件。详见 [`datasets/README.md`](datasets/README.md) 的
  "重新生成两个运动缓存"一节。步骤 3-6 所需的其余内容——checkpoint、event cache、CLIP 文本
  bank、动作/事件字典——均可直接下载。
- Judge 模型的两阶段训练代码不在本仓库（作者后续单独提供），本仓库只提供其正式 checkpoint 与
  应用侧推理代码；同理 RootMotionPredictorV3、时长分配器、两个传统 evaluator、单腿侧别 head 均
  只提供应用侧代码，训练脚本见 [`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md) §3 的说明。
- SLURM 提交脚本因高度绑定作者集群环境（分区名/账户/conda 路径等）未随仓库发布，使用者需根据
  自己的集群/环境自行编写提交脚本，各 python 入口本身已在 `TRAINING_COMMANDS.md` 与
  `docs/experiments/` 中给出完整命令行参数。

## 许可

本仓库混合了作者原创代码与 vendored 的第三方代码，**各目录适用条款不同**，复用前请先确认。

| 路径 | 适用条款 |
|---|---|
| `common/`、`docs/`、`mardm/motionlab_adapters/`、`molingo/motionlab_adapters/`，以及 `motionlab/` 中**除 `motionlab/rfmotion/` 以外**的部分 | [LICENSE](LICENSE)（MIT），作者原创代码 |
| `common/data_utils/common/rotation_conversions.py` | Meta Platforms, Inc.，BSD 式许可（PyTorch3D 的旋转工具）。适用其文件头声明，**不适用**本仓库的 MIT |
| `motionlab/rfmotion/` | **MotionLab** 项目的 vendored 修改版快照，适用其上游许可证，**不适用**本仓库的 MIT。见 [`motionlab/rfmotion/PROVENANCE.md`](motionlab/rfmotion/PROVENANCE.md) |
| `mardm/upstream/` | 上游 MARDM 自身条款（MIT），见 [`mardm/upstream/LICENSE.txt`](mardm/upstream/LICENSE.txt)。原样收录未作改动（已与所记录 commit 的纯净检出逐文件比对确认），见 [`mardm/upstream/PROVENANCE.md`](mardm/upstream/PROVENANCE.md)。本文的接入完全位于 `mardm/motionlab_adapters/` |
| `molingo/upstream/` | 上游 MoLingo 自身条款（Apache-2.0），见 [`molingo/upstream/LICENSE`](molingo/upstream/LICENSE)。该快照**经过改动**以接受本文的 138 维表示，改动与新增文件清单见 [`molingo/upstream/MODIFICATIONS.md`](molingo/upstream/MODIFICATIONS.md)（Apache-2.0 §4(b) 要求） |

⚠️ **SMPL / MPG 组件需要你自行获取许可**。`motionlab/rfmotion/utils/geometry.py` 带有
Max-Planck-Gesellschaft 专有声明且位于评测路径上。与几乎所有基于 SMPL 的动作研究代码一样，
使用前必须自行前往 https://smpl.is.tue.mpg.de/ 获取许可；本仓库不向你授予该部分的任何权利。
全部第三方声明（Meta/Facebook、HuggingFace/Stability AI、MPG）的文件级清单见
[`motionlab/rfmotion/PROVENANCE.md`](motionlab/rfmotion/PROVENANCE.md)。

## 引用

论文接收后将在此补充 BibTeX 引用信息（双盲评审期间暂不提供，以免暴露作者身份）。
