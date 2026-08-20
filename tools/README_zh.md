# tools/ — 定性工具集

*[English version: README.md](README.md)*

一组批处理（非交互）工具，用于**观察动作**而非给动作打分。它们的输入是磁盘上已有的结果——GT 或
生成的 `.npz`——输出是可以看、可以对比、可以放进图里的东西。它们都不训练任何模型，其中只有两个
会加载生成器。

这里的所有工具遵循同一套命令行契约，因此脚本或 agent 无需读源码即可驱动整套工具。机器可读的
索引是 [`TOOLS.json`](TOOLS.json)。

唯一的**交互式**浏览器查看器就在本目录：[`view_motion.py`](view_motion.py)。被它取代的那几个
单一用途 `serve_*` 查看器仍与产出它们的代码放在一起，索引见
[`../docs/qualitative_tools_zh.md`](../docs/qualitative_tools_zh.md)；保留它们，是为了随时能把新
查看器的输出与它们逐字节对拍。

## 目录结构

```
tools/
├── README.md / README_zh.md      本页
├── TOOLS.json                    机器可读清单（自动生成）
├── build_tools_manifest.py       重新生成 TOOLS.json
├── view_motion.py                交互式查看器：多 bank 并排、骨架或 mesh、编辑对
├── view_motion_bank.py           在浏览器里逐个查看单个 bank：骨架回放 + 文本
├── render_motion.py              把 bank 渲染成视频、关键帧或 timelapse 单图
├── build_mesh_bundle.py          构建 EXP1 mesh 对比 bundle
├── compose_saved_clips.py        对已存片段做拼接、混合与重渲染
├── figures/
│   ├── framework_figure_spec.json  框架图背后的全部固定常量
│   ├── gen_single_event_clips.py   生成并排序单事件片段（需要 checkpoint）
│   └── vis_semantic_merged_events.py  GT 与生成并排视频（需要 checkpoint）
└── toolkit/                      共享库；只作为 import 目标，不含入口
    ├── paths.py                  仓库根目录与全部默认路径
    ├── bank_io.py                bank 载入、key 选择、附属文件
    ├── convert.py                rotroot135 <-> joints、motion12 兼容层
    ├── render_backends.py        SMPL-X mesh 与 matplotlib 骨架渲染器
    ├── compose.py                拼接与按部位通道混合
    ├── figure_spec.py            framework_figure_spec.json 的读取器
    ├── cli.py                    下述命令行契约
    ├── viewer_data.py            交互式查看器背后的多 bank 样本索引
    ├── edit_pairs.py             EXP4 编辑对的拼回与 GT 载入
    └── webapp/                   浏览器前端资源：view_motion.html 与 bundle 页面
```

## 命令行契约

本目录下每个工具都满足以下全部约定。

| 约定 | 细则 |
|---|---|
| **参数风格** | 一律 kebab-case：`--out-dir`，绝不写 `--out_dir`。 |
| **输入 bank** | `--bank NAME=PATH`，可重复。单 bank 时 `NAME=` 可省略；`NAME:LABEL=PATH` 可另设显示标签。 |
| **样本选择** | `--keys KEY`（可重复）或 `--keys-file PATH`（每行一个 key）。 |
| **输出根目录** | `--out-dir` 是产物落盘的唯一位置，默认 `outputs/qualitative/<tool>/<run-id>/`。 |
| **相对路径** | 相对仓库根目录解析，而非相对当前工作目录，因此同一条命令在任何位置含义一致。 |
| **`--dry-run`** | 只报告将写入哪些文件，不落盘。它还会**校验解析出来的每一项模型资产**——checkpoint、judge、预测器或人体模型缺失时，以退出码 `3` 结束，错误信息与真实运行时完全一致，且全程不加载任何模型、不需要 GPU。缺失的**数据**输入仍然只是 stderr 上的警告：某个片段尚未由后续步骤生成，是正常状态，不是错误。 |
| **`--json`** | stdout **只有一个** JSON 对象，别无他物；所有日志走 stderr。无论成功、失败还是参数错误，`json.loads(stdout)` 都无需过滤。 |
| **`run_meta.json`** | 凡是写了东西的运行，都会在产物旁写一份：`created_by`、`argv`、`git_rev`、`timestamp`。 |

### 退出码

| 码 | 含义 |
|---|---|
| `0` | 成功 |
| `1` | 其他任何失败 |
| `2` | 参数错误——参数写错、缺少必填参数、子命令不存在 |
| `3` | 某个必需输入缺失或不可读 |

### `--json` 结果对象

```json
{
  "tool": "render_motion",
  "status": "ok",
  "dry_run": false,
  "out_dir": "outputs/qualitative/render_motion/20260101T000000Z",
  "outputs": [{"path": "...", "kind": "video", "written": true, "bytes": 21111}],
  "counts": {"banks": 1, "samples": 1, "rendered": 1},
  "elapsed_sec": 30.986,
  "exit_code": 0
}
```

失败时对象为 `{"tool", "status": "error", "error_type", "error", "exit_code", "dry_run"}`。
部分工具会额外附带 `extra` 对象，放该工具特有的信息。

## 各工具说明

### `view_motion.py`

唯一的交互式查看器。它可以把任意多个 bank 放到同一个舞台上，在侧边栏按样本列出各自的条件文本，
并以骨架或 SMPL-X mesh 回放选中的样本。全程不落盘任何文件。

它把原先分散在五个页面里的能力合到了一起：

| 它接手了谁的活 | 该页面贡献了什么 |
|---|---|
| `view_motion_bank.py` | 样本侧边栏——动词、帧长、条件文本——以及回放 |
| `serve_smpl_mesh_viewer.py` | SMPL-X mesh 舞台、取色器、地板，以及快照合成器 |
| `serve_rotroot135_compare.py` | 多个 bank 同台，每个 bank 一个可见性勾选框 |
| `serve_qualitative_npz_picker.py` | 跨 bank 的 key 交集与 event cache 元数据 |
| `viz_edit_results.py` / `viz_edit_pairs_review.py` | EXP4 编辑对，把生成段拼回 GT 上下文中 |

五个原始脚本全部原地保留，一个都没有删除；本工具只做新增。

其中两个只被**部分**接手，缺掉的部分是有意为之，不是遗漏：

* `serve_rotroot135_compare.py` 还能在运行时用 root predictor 重新预测根轨迹、现场派生额外的 bank
  （`--rootpred_*`），能读取按 run 编号的结果目录（`--noroll_runs_dir`、`--rollout_runs_dir`、
  `--default_run`，页面上还有 run 选择器），并能从原始动作加 event cache 合成 GT，而不要求 GT 已经
  导出成 bank。这些这里都没有——把它们搬过来就意味着本查看器要加载 checkpoint，而"不需要模型、
  大 bank 秒开"恰恰是它最有价值的性质。需要这些功能时请用原脚本。
* `viz_edit_results.py` 还会画一条标出编辑位置的时间轴条、提供 *follow root* 相机、在字幕里高亮被
  替换的短语，并把各方法排成 2×2 网格。拼接出来的动作本身在这里是逐字节相同的，缺的只是这部分呈现。

```bash
python tools/view_motion.py \
  --bank gt=docs/experiments/demo20_gt_blended_rotroot135.npz \
  --bank ec=motionlab/vis/molingo_wavecheck/event_exp3/mol_event_exp3_demo20_seed300_run00.npz \
  --bank fs=motionlab/vis/molingo_wavecheck/fullseq_exp3/mol_fs_exp3_demo20_seed300_run00.npz \
  --intersect --port 0 --json
```

**多 bank 同台。** 每个 `--bank NAME=PATH` 成为舞台上的一条 track，各有自己的颜色与可见性勾选框。
侧边栏会逐样本标出哪些 bank 拥有该 key；`--intersect`（或页面上的 *shared keys only* 勾选框）把
列表收窄到所有 bank 都有的 key——挑选“所有方法都产出过”的样本时就靠它。`Spread`、`Gap`、`Axis`
三个控件把可见的 bank 在舞台上横向拉开，避免互相重叠。

**骨架或 mesh。** 骨架是默认模式，**不需要 SMPL 人体模型、不需要 torch、也不需要 GPU**：关节由纯
NumPy 的固定 rest 骨架前向运动学恢复；帧长直接从 NPZ 成员头部读取，而不是解压每个样本，因此四千
样本的 bank 也能秒开。mesh 走真正的中性 SMPL-X 前向运动学，因此需要 `--smpl-model`；它是惰性计算
的——只算当前选中的样本，且只算勾选可见的 bank。没有人体模型时页面照常完整服务，`Mesh` 按钮会给出
不可用的原因，而不是崩溃。

**条件文本**按固定顺序解析，命中即止：bank 内的 `<key>::text` 条目 → `--text-map`（JSONL side
file）→ `--event-cache`（先 `local_text`，再 `caption`）。`--keys-file` 可把侧边栏限制在一份写好的
key 清单内。

**快照。** `Shot frame`、`Undo`、`Clear`、`Compose PNG` 的行为与 `serve_smpl_mesh_viewer.py` 完全
一致，包括合成规则——快照按帧号排序，第 *i*（共 *n*）张按 `0.78*(1-t)` 向白色提亮、以
`0.56 + 0.40*t` 的不透明度绘制、并沿 spread 轴偏移——以及下载文件名
`<key>_timelapse_<帧号>.png`（帧号从 1 开始）。`render_motion.py --export-timelapse` 在离线端复现
同一套合成规则。骨架模式下也能合成，所以没有人体模型时同样可以导出图用单帧。

**编辑模式。** `--pairs-json` 会把侧边栏切换成 EXP4 编辑对。每个生成的 B 段会被刚体拼回未改动的 GT
上下文之间——该段首帧的根平移与 yaw 对齐到前缀的末帧，后缀再对齐到该段的末帧，两处接缝都不做过渡
混合——这样看到的是“编辑发生在原动作里”，而不是孤立的一段。`--motion-dir` 提供 GT；`--ec-dir`、
`--fs-dir`、`--ctx-dir` 各增加一条生成 track，目录内的多次 run 会按 key 取平均。不给任何生成目录
时，它退化为审阅编辑对本身：源动作与供体动作并排显示，并给出 A、B 两个事件的帧边界。

```bash
python tools/view_motion.py \
  --pairs-json datasets/thesis/edit_workspace/edit_pairs_v5.json \
  --motion-dir datasets/HumanML3D/single_motionnew \
  --port 0 --json
```

`--port 0` 自动选空闲端口；默认只绑定回环地址，`--host` 指向别处时会告警，并打印远程使用所需的
`ssh -L` 命令。

#### `--joint-backend`

`approx`（默认）是 `view_motion_bank.py` 与两个编辑查看器一直在用的免模型重建。`smpl_fk` 走真正的
SMPL 前向运动学，需要 `--smpl-model`。两者都把 pelvis 放在存储的根平移处，因此除真实的 FK 差异外
互相一致。`serve_qualitative_npz_picker.py` 与 `serve_rotroot135_compare.py` 则都保留了 SMPL 的
pelvis rest 偏移，它们的关节比这里恒定偏移 `(0.003, -0.351, 0.012)` m——在它们各自自适应缩放的画布里
看不出来，但放到本页面带地板的舞台上就会让人物错位。若某张图的样本当初是在这两个页面里挑的，人物在
这里会低这么多；姿态本身不受影响。

#### 为什么原始脚本还留着

每一项能力都在真实仓库数据上、用同一样本同一输入文件，与它出处的那个页面对拍过：

* `view_motion_bank.py` —— `/api/sample` 的骨架关节**逐字节相同**。
* `serve_smpl_mesh_viewer.py` —— `/vertices.bin`、`/joints.bin`、`/faces.bin` **逐字节相同**，
  bounds 元数据也一致。
* `viz_edit_results.py` —— 在全部 97 个编辑对、两个生成目录都载入的情况下，拼接后的关节、改写后的
  字幕、以及各 track 的编辑边界均**逐字节相同**。
* `viz_edit_pairs_review.py` —— 差异仅来自本查看器对所有 JSON 数组统一施加的 5 位小数取整
  （`max |diff| = 5.1e-6` m）；把原脚本的 float32 输出按同样方式取整，可**逐元素完全复现**本页输出。
* `serve_rotroot135_compare.py` 与 `serve_qualitative_npz_picker.py` —— **并非**逐字节相同，差的正是
  上文 `--joint-backend` 里说的那个恒定 pelvis 偏移。姿态一致，离地高度不同。

保留原始脚本，正是为了让这些对拍随时可以重做。


### `view_motion_bank.py`

为单个 bank 起一个浏览器查看器。侧边栏列出全部样本——动词或名称、帧长、以及 bank 自带的条件文本；
选中某个样本后，主视栏以 22 关节骨架动画回放它。这是查看一次生成结果最快的方式：不落盘任何文件，
也不需要 SMPL 人体模型。

`--port 0` 会自动选一个空闲端口，并打印远程使用所需的 `ssh -L` 命令。加 `--json` 时会在开始服务前
把 URL 与样本数输出到 stdout，方便调用方找到刚启动的服务。

```bash
python tools/view_motion_bank.py \
  --bank motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/eval_npz/run_00.npz \
  --port 0 --json
```

若 bank 的 key 不带 `::text` 条目，可用 `--text-map` 从 JSONL side file 补充文本。

### `render_motion.py`

渲染一个或多个 bank。`--backend mesh`（默认）走中性 SMPL-X 正向运动学并用 pyrender 渲染；
`--backend skeleton` 渲染本仓库的 matplotlib 骨架动画，不需要 SMPL body model。

```bash
python tools/render_motion.py \
  --bank raise=motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/custom_single_event_demo/02_raise_rhand_BEST.npz \
  --out-dir outputs/qualitative/render_motion/raise --json
```

`--export-timelapse` 会产出那张原本只能由人点击交互式 mesh 查看器的 "Compose PNG" 按钮才能得到的
叠影单图。它采用与该页面相同的合成规则——按帧序排列，第 t 张按 `0.78·(1−t)` 向白色提亮，
不透明度为 `0.56 + 0.40·t`，沿 x 轴间隔 `0.42 m` 铺开——以及相同的文件名约定
`<key>_timelapse_<从1开始的帧号>.png`。它复现的是**合成方式，而非着色**：本工具用 pyrender 渲染，
页面用 WebGL 渲染，两张 PNG 并非逐像素一致。

### `build_mesh_bundle.py`

构建 EXP1 并排 mesh 对比。`--emit served`（默认）写出 bundle 及一个极小的本地服务脚本；
`--emit static` 把已有 bundle 转成一个可双击直接打开的 HTML；`--emit both` 两者都做。

```bash
python tools/build_mesh_bundle.py --emit both --json
```

**默认 `--out-dir` 与 `manifest.json` 的 schema 是已发布的论文图契约。** 把该 manifest 变成论文
面板的生成器不在本仓库内，因此 schema 的改动无法在仓库内验证，一旦改动就会让已发表的图悄无声息地
不可复现。只有在构建一个无关的对比时才应改 `--out-dir`。

bundle 需要两个 vendored 浏览器文件。它们原来所在的 `web_vendor/` 目录不在发布树中，因此本工具会
退而从已有 bundle 的 `vendor/` 目录取；两处都没有时给出明确的退出码 3 错误。

### `compose_saved_clips.py`

对已存在的片段操作，用一个位置参数指定子命令：

| 子命令 | 作用 | 是否需要 checkpoint |
|---|---|---|
| `concat` | 尾部对齐两段片段并拼接，在接缝处平滑旋转跳变 | 否 |
| `blend-parallel` | 按部位混合：一段占据下半身与根，另一段占据双手 | 仅 judge，`--no-eval` 可跳过 |
| `blend-timed` | 同上，但覆写只发生在一个帧窗口内 | 仅 judge，`--no-eval` 可跳过 |
| `rerender` | 用 SMPL 正向运动学重建关节并重渲染预览 | 否 |
| `regen-verify` | 按记录的 seed 重新生成已存赢家并校验可复现 | 是 |

```bash
python tools/compose_saved_clips.py concat --out-dir outputs/qualitative/compose_saved_clips/chain --json
```

所有参数都是全局的，可写在子命令前后任意一侧。`rerender` 与 `regen-verify` 默认把副本写进
`--out-dir`，只有加 `--in-place` 才会改动源片段。

### `figures/gen_single_event_clips.py` 与 `figures/vis_semantic_merged_events.py`

仅有的两个会加载生成器的工具。`gen_single_event_clips.py` 产出 `compose_saved_clips.py` 所消费的
`*_BEST.npz`；`vis_semantic_merged_events.py` 为固定事件列表渲染 GT 与生成的并排对比。两者所需的
checkpoint 见 [`../CHECKPOINTS_zh.md`](../CHECKPOINTS_zh.md)。

两者都不复制模型代码：生成、打分与重建全部来自 `motionlab/` 下对应的模块，那里仍是唯一实现。

## `framework_figure_spec.json`

论文框架图背后的固定常量——用哪几段片段、四条 instance 的提示词与时长、12 帧接缝窗口、
`[0.6, 1.6)` 秒的覆写区间、每段片段占据哪些部位——原本是模块级常量，且被另外五个脚本从第六个脚本
里 import。现在它们集中在一个 JSON 文件里，运行时读取。

实际好处是：复现已发表的图与合成你自己的片段，走的是**完全同一条代码路径**。复制该文件、改掉数值、
传 `--spec 你的副本.json` 即可。

## 换一个模型来跑这些工具

这些工具加载哪个训练好的模型，没有一处是写死在代码里的。每一项模型资产都是
`framework_figure_spec.json` 里的一个值，而每一个这样的值都有一个覆盖它的命令行参数；
因此把工具指向以后新训练的模型，不需要改任何代码。

| 资产 | 参数 | 使用它的工具 | 配置文件中的键 |
|---|---|---|---|
| 生成器实验目录 | `--exp-dir` | `gen_single_event_clips`、`vis_semantic_merged_events`、`compose_saved_clips regen-verify` | `experiment_dir` / `semantic_merged_events.experiment_dir` |
| 生成器 checkpoint | `--checkpoint` | 同上 | `checkpoint` / `semantic_merged_events.checkpoint` |
| 动作/部位 judge | `--judge-config`、`--judge-checkpoint`、`--judge-asset-cwd` | `gen_single_event_clips`、`compose_saved_clips blend-parallel` / `blend-timed` | `judge.*` |
| 根轨迹预测器 | `--root-predictor-config`、`--root-predictor-checkpoint`、`--root-predictor-mean`、`--root-predictor-std` | `gen_single_event_clips`、`compose_saved_clips regen-verify` | `root_predictor.*` |
| CUSTOM138 mean / std | `--mean`、`--std` | `vis_semantic_merged_events` | `semantic_merged_events.mean` / `.std` |
| SMPL-X 人体模型 | `--smpl-model` | 所有会渲染的工具 | 不在配置文件里：`gen_single_event_clips` 与 `compose_saved_clips` 从实验 config 读取，`render_motion` 与 `build_mesh_bundle` 默认用 `datasets/models/SMPLX_NEUTRAL.npz`，`vis_semantic_merged_events` 在惯用位置里搜索 |

以上参数的默认值都是空字符串，含义是「用 `--spec` 里的值」；因此一个都不传时，行为与
已发表结果完全一致。

### 两种换法

**只换一两项：直接传参数。**

```bash
python tools/figures/gen_single_event_clips.py \
  --exp-dir  path/to/your_experiment \
  --checkpoint path/to/your_experiment/checkpoints/epoch=NNN.ckpt \
  --instances 02_raise_rhand --n-candidates 4 --json
```

**一次换多项：复制那份配置文件。** 这是更干净的做法：整套模型于是集中在一个可供审阅的
文件里，而不是散在一条很长的命令行上，并且同一份文件可以驱动本目录下的所有工具：

```bash
cp tools/figures/framework_figure_spec.json my_model_spec.json
# 修改 experiment_dir、checkpoint、judge.*、root_predictor.* ……
python tools/figures/gen_single_event_clips.py --spec my_model_spec.json --json
python tools/compose_saved_clips.py regen-verify --spec my_model_spec.json --json
```

命令行参数的优先级高于副本里的值，因此两者可以混用。

### 在开跑之前先确认换对了

`--dry-run --json` 会在不加载任何模型的前提下解析出全部模型路径，放在 `extra.models` 里报告；
其中任何一项缺失都会**以退出码 `3` 结束**，错误信息与真实运行时给出的 `MissingInputError` 完全一致。
这正是在提交 GPU 任务之前应该先跑的那一趟廉价检查：

```bash
python tools/figures/gen_single_event_clips.py --dry-run --json \
  --checkpoint path/to/your.ckpt | python -m json.tool
```

```console
$ python tools/figures/gen_single_event_clips.py --dry-run --json --checkpoint no/such.ckpt
{"tool": "gen_single_event_clips", "status": "error", "error_type": "MissingInputError",
 "error": "generator checkpoint not found: no/such.ckpt", "exit_code": 3, "dry_run": true}
$ echo $?
3
```

只有本次工作真正会加载的资产才会被校验，因此校验集合按子命令而定：`concat` 与 `rerender` 根本不加载
模型；`blend-parallel` / `blend-timed` 在 `--no-eval` 下也从不打开 judge——此时 judge checkpoint 缺失
只会在 stderr 上提示，运行照常成功。

### 哪些能换，哪些换不了

**支持：本仓库自己的 rfmotion 系代码训练出来的另一个 checkpoint。**
`tools/` 里没有任何地方写死网络结构，结构是加载时从实验目录内的 `config_*_train.yaml` 读出来的：
`cfg.model.model_type` 决定加载 `motionlab/rfmotion/models/modeltype/` 下的哪个模块，而 CUSTOM138
的归一化统计量来自同一份 config 构建出的 datamodule。由此有两个推论：

* **`--exp-dir` 与 `--checkpoint` 必须成对。** 实验目录里的 config 决定了把 checkpoint 的权重
  装进哪个网络。只把 `--checkpoint` 换成另一次训练的产物、而 `--exp-dir` 还停在旧目录，装进去的
  就是错误的结构。
* 对 `gen_single_event_clips` 与 `compose_saved_clips regen-verify` 而言，**不需要**另外传
  CUSTOM138 的 mean/std：它们随 `--exp-dir` 自动变化。

此外，生成路径要求模型是 rectified-flow 类型的：它会调用 `text_encoder`、`diffusion_reverse`、
`decode_latent_into_motion`（`vis_semantic_merged_events` 还会调用 `get_paired_motion_one` 与
`encode_motion_into_latent`），并检查 `condition_type`——`gen_single_event_clips` 要求 `text`，
`vis_semantic_merged_events` 要求 `source_text`——且拒绝 VAE 模型。

**不支持：其他结构族的模型。** MARDM 与 MoLingo 的 checkpoint 无法通过这些参数加载。这一点值得
说清楚，因为它失败的位置和直觉不同：`motionlab/rfmotion/models/modeltype/mardm.py` 是存在的，
所以写着 `model_type: mardm` 的 config 确实能被同一个工厂**构造出来**；但那个类对外暴露的是
`generate_motion`，并没有实现 `diffusion_reverse`、`encode_motion_into_latent` 或
`decode_latent_into_motion`，于是工具会抛 `AttributeError`，而不是给出一条清楚的错误信息。
这两族模型有自己的入口，分别在 `mardm/` 与 `molingo/` 下；这些参数不构成它们之间的桥梁。

**不匹配的 checkpoint 可能悄无声息地「加载成功」。** `vis_semantic_merged_events` 以
`strict=False` 恢复权重，并把 `[load_model] missing=N, unexpected=M` 打到 stderr。这两个数不为 0，
就意味着网络有一部分仍是随机初始化，产出的结果没有意义。在相信一段视频之前，先看这两个数。

**换 judge 要连换三个值。** judge 会以相对当前工作目录的路径打开 `HumanML3D/action_dic.pkl` 和它的
归一化统计量，`--judge-asset-cwd` 就是为此而存在的；资产放在别处的 judge 需要三个参数一起传。
同时，它的动词头集合必须覆盖你要打分的那些动词。

**`--smpl-model` 不是生成器。** 它选择的是做正向运动学与渲染用的 SMPL-X 人体模型，与产出旋转的
是哪个动作模型无关。

## 依赖

mesh 后端需要 `pyrender`、`trimesh`、`smplx`，以及一份本仓库**不**再分发的 SMPL-X body model，
许可说明见 [`../motionlab/rfmotion/PROVENANCE.md`](../motionlab/rfmotion/PROVENANCE.md)。这些依赖
均为惰性 import，因此 `--help` 与 `--dry-run` 在缺包时照常可用，且 `--dry-run` 会在你投入一次长任务
之前先报出缺了哪些。

## 重新生成 `TOOLS.json`

`TOOLS.json` 是自动生成的，不要手改。每条参数记录都直接从各工具自己的 `argparse` 定义读出，因此
清单不可能与代码脱节：

```bash
python tools/build_tools_manifest.py            # 重写
python tools/build_tools_manifest.py --check    # 过期则退出码 1
```

散文字段来自各工具模块内的 `TOOL_MANIFEST` 字典，与它们描述的代码放在一起。生成结果不含时间戳，
因此在未改动工具的情况下重新生成会得到逐字节相同的文件。
