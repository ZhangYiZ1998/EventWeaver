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
- `custom138/canonical_ids_v2.jsonl`：EXP2 依据的 1934 条冻结 canonical 顺序。两条支路读的是同一份，
  这正是它们逐样本输出可比的前提
- `custom138/edit_pairs_v5.json`：EXP4 评测所用的 97 对替换 pair，含源/目标动作 id、被替换区间边界、
  以及每对的 part-match 资格。其中含 HumanML3D 原句文本——该文本由 HumanML3D 作者以 MIT 自行分发，
  故此处一并再分发，不要求读者自行重建
- `animation/newproj/motion_event_cache_raw30_v3/{split_report_verb74_stratified,verb_whitelist_ge100_plus_selected_50_100,mirror_train_augmentation_report,target_verb_reextract_report}.json`：event 提取/动词白名单/镜像增强等过程报告

## 需自行下载后放置的内容（软链接占位，见对应位置）

以下均为本地开发用软链接（指向集群绝对路径），已在 `.gitignore` 中排除，**克隆本仓库后这些位置会是空的/失效的**，需按下方说明下载真实数据后放到同名位置：

| 路径 | 内容 | 来源与体量 |
|---|---|---|
| `HumanML3D/single_motion/` | 旧版 per-joint **motion18** 缓存，`(T, 52, 18)` float64，每关节布局为 `[pos(3), vel(3), rot6d(6), rot6d_vel(6)]`；两个 legacy 评测器以它作为 `MOTION_ROOT` | 本文基于 [HumanML3D](https://github.com/EricGuo5513/HumanML3D) 生成，约 84GB。**不可再分发**：它是源自 AMASS 的 SMPL 运动数据，HumanML3D 官方仓库同样因 AMASS 的分发条款而不提供运动数据。需自行重新生成，见下文 |
| `HumanML3D/single_motionnew/` | per-joint **motion16** 缓存，`(T, 52, 16)` float32，每关节布局为 `[pos(3), vel(3), rot6d(6), aligned_rel_xz(2), aligned_rel_xz_vel(2)]`，即 `assets.yaml` 中的 `MOTION_ROOT`，本文模型训练与评测实际使用的就是它。注意 138 维的 CUSTOM138 向量**从不落盘**，而是在 dataloader 中逐样本推导，见下文 | 本文由 `single_motion/` 转换得到，约 38GB。因同样的 AMASS 原因**不可再分发**，可用仓库内附的转换脚本重新生成，见下文 |
| `HumanML3D/texts/` | HumanML3D 官方文本描述 | 官方仓库内以 `HumanML3D/texts.zip` 直接提供（MIT），请从官方获取，本仓库不重复分发 |
| `HumanML3D/actdisdata.pkl`、`action_dic.pkl`、`traindis5_dic.pkl`、`traindis_dic.pkl` | 动作/事件标注字典（judge 模型、event_processing 多处脚本依赖） | 本文提取，合计约 11MB。其中只含动词原形、HumanML3D motion id、帧区间与身体部位分组向量，不含任何描述文本，故随本文一并分发：[下载目录](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx)下的 `annotation_dicts/` |
| `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_{train,val,test}.json` 及 `_sempart` 变体 | 本文核心 event 边界标注缓存（每条 motion 的 event 切分/时间边界），即 `assets.yaml` 中 `EVENT_CACHE_TRAIN/VAL/TEST` | 本文提取，连同下一行 CLIP bank 共约 310MB：[下载目录](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx)下的 `event_cache/` |
| `animation/newproj/motion_event_cache_raw30_v3/{local,modifier}_text_clip_bank_vitl14_336.pt` | event 文本片段的 CLIP ViT-L/14-336 编码缓存 | 由上述 event cache 文本经 CLIP 编码生成，同一 `event_cache/` 下载目录 |

下载/生成后，直接用真实文件或目录替换同名的软链接位置即可，无需改动任何脚本中的路径配置。

### 下载文件的放置位置

[下载目录](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx)中，数据资产
放在两个子目录里，与 [`CHECKPOINTS.md`](../CHECKPOINTS.md) 记录的 checkpoint 子目录并列。所有文件
均保持原名，放置就是一次普通复制：

| 下载得到的文件 | 放到（仓库相对路径） |
|---|---|
| `event_cache/motion_event_cache_{train,val,test}.json` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `event_cache/motion_event_cache_{train,val,test}_sempart.json` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `event_cache/{local,modifier}_text_clip_bank_vitl14_336.pt` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `annotation_dicts/{actdisdata,action_dic,traindis_dic,traindis5_dic}.pkl` | `datasets/HumanML3D/` |

校验方式与 checkpoint 相同，在仓库根目录执行：

```bash
sha256sum -c DATA_ASSETS.sha256
```

### 重新生成两个运动缓存

两个运动缓存都不可再分发，需要本地重建。整条链路分三段，其中只有中间一段是本文特有的：

**第 0 段 — HumanML3D → `single_motion/`（motion18）。** 先运行 HumanML3D 官方预处理
（`raw_pose_processing.ipynb` 及其后续 notebook）得到源自 AMASS 的 SMPL 参数，再用
[`common/data_utils/common/datautil.py`](../common/data_utils/common/datautil.py) 中的
`split_motion()` 构造 per-joint motion18 布局：它接收根平移 `[B, T, 3]`、22 关节 rot6d
`[B, T, 132]` 和一个 SMPL body model，返回 `[B, T, J, 18]`。**本仓库不提供这一段的批处理脚本**
——它依赖 AMASS 下载与我们无权再分发的 SMPL 模型文件，我们不发布自己无法让你端到端跑通的脚本。
上面这个函数就是本文实际使用的转换。

**第 1 段 — `single_motion/` → `single_motionnew/`（motion16）。** 这一段随仓库提供：

```bash
python common/event_processing/trainfile/tools/build_single_motionnew_cache.py \
    --src datasets/HumanML3D/single_motion \
    --out datasets/HumanML3D/single_motionnew
```

它调用的 `motion18_to_motion16` 与评测包使用的是同一个函数，因此重建出的缓存不会与评测器对
motion16 的定义产生偏移。与作者本地缓存抽样比对，结果在 float32 舍入精度内一致
（最大绝对误差约 1.8e-07）。

**第 2 段 — motion16 → CUSTOM138。** 无需执行任何脚本：
[`motionlab/rfmotion/data/Custom138.py`](../motionlab/rfmotion/data/Custom138.py) 中的
`_motion16_to_138` 在 dataloader 内逐样本推导出 `[22x6 rot6d (132) | root_pos (3) | root_vel (3)]`
这一 138 维向量。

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
