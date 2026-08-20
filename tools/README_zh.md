# tools/ — 定性工具集

*[English version: README.md](README.md)*

一组批处理（非交互）工具，用于**观察动作**而非给动作打分。它们的输入是磁盘上已有的结果——GT 或
生成的 `.npz`——输出是可以看、可以对比、可以放进图里的东西。它们都不训练任何模型，其中只有两个
会加载生成器。

这里的所有工具遵循同一套命令行契约，因此脚本或 agent 无需读源码即可驱动整套工具。机器可读的
索引是 [`TOOLS.json`](TOOLS.json)。

**交互式**浏览器查看器属于另一族，不在本目录内。它们仍与产出它们的代码放在一起，索引见
[`../docs/qualitative_tools_zh.md`](../docs/qualitative_tools_zh.md)。

## 目录结构

```
tools/
├── README.md / README_zh.md      本页
├── TOOLS.json                    机器可读清单（自动生成）
├── build_tools_manifest.py       重新生成 TOOLS.json
├── view_motion_bank.py           在浏览器里逐个查看 bank：骨架回放 + 文本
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
    └── webapp/                   写入生成 bundle 的浏览器前端资源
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
| **`--dry-run`** | 只报告将写入哪些文件，不落盘。同时会提示哪些必需输入当前缺失。 |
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
