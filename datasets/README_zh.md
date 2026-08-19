# 数据集目录说明

*[English version: README.md](README.md)*

本目录结构与 `motionlab/configs/assets.yaml` 中 `CUSTOM138` 数据配置的相对路径一致（`assets.yaml` 内的 `../datasets/...` 即指向本目录），因此**脚本无需修改路径**，只需按下方说明补齐软链接指向的真实数据即可运行。

## 评测包：event138_eval_pkg / eval138_bundle

`event138_eval_pkg/`（新版）与 `eval138_bundle/`（旧版）为两套 FID/MMDist/R@ 检索评测代码，**两者内部都用 `Path(__file__).resolve().parent.parent` 自动把自己的上一级目录当作 `DATASETS_ROOT`**，因此必须放在 `datasets/` 这一级、不能移到 `common/` 等其他目录（早期整理仓库时曾误放到 `common/` 下导致 `DATASETS_ROOT` 算错，已修正）。

- 新脚本（`motionlab/export_*.py`、`common/event138_eval_pkg/...` 等当前维护路径）用 `event138_eval_pkg/`
- 部分历史评测流程（EXP1/EXP2/EXP5 的旧指标评测，原作者自己的 SLURM 提交脚本未随仓库发布）仍直接调用 `eval138_bundle/scripts/eval_ab_chain_event138.py` 等，两包 `lib/` 下的核心文件（`flexible_clip_evaluator.py`、`extract_chain_embeddings.py`、`metrics.py`）内容相同，但 `scripts/` 下脚本命名和覆盖范围不同，并非严格互相替代，故两者都收录
- 两包的 `checkpoints/` 均为软链接占位，见各自目录下 `checkpoints/README.md`

## 已随仓库提供的真实文件（体积小，我们自己的划分/统计结果）

- `HumanML3D/split/*.txt`：train/val/test 划分 ID 列表，含 `event74_stratified`（按 74 类事件动词分层抽样）与 `humanml_usable`（可用于 event 提取的子集）变体
- `HumanML3D/split_eventcache_raw30_v3/*.npy`：event 对齐起始帧的均值/方差统计
- `HumanML3D/{mean,std,mean_new,std_new,mean_b_legacy16,std_b_legacy16,mean_vec,std_vec}.npy`：各特征版本的归一化统计量
- `custom138/{Mean,Std}.npy`：CUSTOM138（138 维事件特征）归一化统计量
- `animation/newproj/motion_event_cache_raw30_v3/{split_report_verb74_stratified,verb_whitelist_ge100_plus_selected_50_100,mirror_train_augmentation_report,target_verb_reextract_report}.json`：event 提取/动词白名单/镜像增强等过程报告

## 需自行下载后放置的内容（软链接占位，见对应位置）

以下均为本地开发用软链接（指向集群绝对路径），已在 `.gitignore` 中排除，**克隆本仓库后这些位置会是空的/失效的**，需按下方说明下载真实数据后放到同名位置：

| 路径 | 内容 | 来源与体量 |
|---|---|---|
| `HumanML3D/single_motion/` | HumanML3D 原始 263 维 per-motion 特征缓存 | 由官方 [HumanML3D](https://github.com/EricGuo5513/HumanML3D) 数据预处理生成，约 84GB |
| `HumanML3D/single_motionnew/` | 本文 CUSTOM138（138 维事件特征）per-motion 缓存，即 `assets.yaml` 中 `MOTION_ROOT` | 本文对 HumanML3D 重新提取，约 38GB，[TODO：上传后补充下载链接] |
| `HumanML3D/texts/` | HumanML3D 官方文本描述 | 官方仓库自带，本仓库不重新分发 |
| `HumanML3D/actdisdata.pkl`、`action_dic.pkl`、`traindis5_dic.pkl`、`traindis_dic.pkl` | 动作/事件标注字典（judge 模型、event_processing 多处脚本依赖） | 本文提取，因可能内嵌 HumanML3D 官方文本片段，暂未确认可再分发条款，[TODO：确认后补充下载链接] |
| `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_{train,val,test}.json` 及 `_sempart` 变体 | 本文核心 event 边界标注缓存（每条 motion 的 event 切分/时间边界），即 `assets.yaml` 中 `EVENT_CACHE_TRAIN/VAL/TEST` | 本文提取，约 310MB（含下一行 CLIP bank），[TODO：上传后补充下载链接] |
| `animation/newproj/motion_event_cache_raw30_v3/{local,modifier}_text_clip_bank_vitl14_336.pt` | event 文本片段的 CLIP ViT-L/14-336 编码缓存 | 由上述 event cache 文本通过 CLIP 编码生成，同上 |

下载/生成后，直接用真实文件或目录替换同名的软链接位置即可，无需改动任何脚本中的路径配置。

## 仓库内部结构别名（`datasets/{newproj,common,models,data,evalutil}`）

这 5 个是**仓库内部结构软链接**（非需下载的外部数据），已随仓库提交追踪（不在 `.gitignore` 里）：

```
datasets/newproj   -> ../common/event_processing
datasets/common    -> ../common/data_utils/common
datasets/models    -> ../common/judge_model
datasets/data      -> ../common/data_utils/data
datasets/evalutil  -> ../common/data_utils/evalutil
```

原因：整理仓库时把原集群上 `datasets/{newproj,common,models,data,evalutil}` 这些**平级兄弟目录**分别重新归类到了 `common/` 下的不同子目录，但 `common/event_processing/` 内部约 150 个文件用的是绝对导入（`from newproj.xxx`、`from common.xxx`、`from models.xxx`、`from data.xxx`），这些导入方式要求对应目录仍然是 `datasets/` 的直接子目录。没有改动这些已验证过的内部代码，而是用软链接把原有的平级结构在 `datasets/` 下还原，脚本无需改动即可正常 `import`。

同理，`motionlab/datasets/custom138`、`common/judge_model/SMPLX_NEUTRAL.npz`、以及 `datasets/checkpoints/newproj/root_predictor_v{1,3}_*/`、`datasets/mean_std/{global_mean,global_std}.npy` 也是本地开发用软链接（已在 `.gitignore` 中）：部分核心脚本（如 `infer_custom138_examples.py`）里的路径常量是相对 `DATASETS_ROOT` 硬编码的具体子路径，而非仅仅相对 `common/judge_model/checkpoints/` 的新命名，所以这几个 checkpoint 在仓库里通过两条不同相对路径都能访问到（同一份真实文件）。

## 说明

- `HumanML3D/split/backup_before_event74_stratified_*/`、各类 `_tmp_*`、`*_before_*backup*.npy` 为历史调试留存文件，未收录。
- MARDM、MoLingo 的数据接口另见其各自 `motionlab_adapters/` 与 `upstream/` 下的说明。
