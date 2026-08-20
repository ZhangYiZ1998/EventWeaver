# 定性检视工具

*[English version: qualitative_tools.md](qualitative_tools.md)*

本仓库附带一组用于**观察动作**（而非给动作打分）的小工具。它们都不训练、不评测：输入是磁盘上
已有的结果（GT 或生成的 `.npz`），输出是可以看、可以对比、可以放进图里的东西。

它们按"和产出它们的代码放在一起"的原则分散在各处，而不是集中在一个目录里。本页就是索引；每个
条目说明它吃什么、吐什么、怎么启动。路径均相对仓库根目录。

开始前两点说明：

- 标注 **交互式** 的工具会起一个本地 web 服务并在浏览器打开页面。它们的用途就是让人用眼睛看，
  因此没有批处理模式。
- 渲染 SMPL mesh 的工具需要 SMPL body model，本仓库**不**再分发，见
  [`../motionlab/rfmotion/PROVENANCE.md`](../motionlab/rfmotion/PROVENANCE.md) 的许可说明。

> **凡是非交互的用途，请从这里开始。** 批处理工具现已在 [`../tools/`](../tools/README_zh.md) 下
> 有统一入口，共享同一套命令行契约：kebab-case 参数、`--bank NAME=PATH`、唯一的 `--out-dir`、
> `--dry-run`、`--json`（stdout 只输出一个 JSON 对象），以及成文的退出码。
> [`../tools/TOOLS.json`](../tools/TOOLS.json) 是机器可读索引。下文列出的原脚本仍可正常运行，
> 未被移动也未被删除，但优先使用 `tools/` 入口。

> **大多数交互式用途也请从这里开始。** [`../tools/view_motion.py`](../tools/view_motion.py) 把下文
> 其中四个页面各自做的事合并成了一个入口：任意多个 bank 放到同一舞台、每个 bank 一个可见性勾选框，
> 以骨架或 SMPL-X mesh 回放选中样本，沿用原有的快照合成器，并可用 `--pairs-json` 切换到 EXP4
> 编辑对。与 `motionlab/viz_npz.py`、`serve_smpl_mesh_viewer.py`、`viz_edit_results.py` 对拍，其输出
> **逐字节相同**，对这三个而言可直接替换。
>
> 它**不能**替代 `serve_rotroot135_compare.py`——后者还会在运行时用 root predictor 现场派生新
> bank、读取按 run 编号的结果目录、并从原始动作加 event cache 合成 GT。另需注意：
> `serve_rotroot135_compare.py` 与 `serve_qualitative_npz_picker.py` 放置 pelvis 的位置比
> `view_motion.py` 恒定偏移 `(0.003, -0.351, 0.012)` m，详见
> [`../tools/README_zh.md`](../tools/README_zh.md) 的 `--joint-backend` 说明。下文每个原始脚本都保留
> 着，保留它们正是为了让这些对拍随时可以重做。

## 浏览生成结果

| 工具 | 输入 | 输出 |
|---|---|---|
| [`motionlab/viz_npz.py`](../motionlab/viz_npz.py) | 任意 rotroot135 `.npz`（可选附文本 `.jsonl`） | `localhost:8765` 交互式骨架播放器 |
| [`common/event_processing/trainfile/tools/serve_chain_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_chain_npz_viewer.py) | chain 产物（`{motionID}::txt00` → `[T,135]`，附 `::text`） | `localhost:8797` 交互式骨架播放器 |
| [`common/event_processing/trainfile/tools/serve_rotroot135_compare.py`](../common/event_processing/trainfile/tools/serve_rotroot135_compare.py) | GT + **多个** rotroot135 bank 同时载入 | 多路对比页，每个 bank 一个复选框 |
| [`common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py`](../common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py) | 一个 rotroot135 bank + event cache | 人工挑选定性展示样本的页面 |

四者均为交互式。其中第一、第三、第四个，现在应优先使用
[`../tools/view_motion.py`](../tools/view_motion.py)——`serve_rotroot135_compare.py` 的例外情况见上方
提示框。`serve_chain_npz_viewer.py` 使用自己的一套 key 格式，没有替代品。

## 检视编辑实验（EXP4）

| 工具 | 输入 | 输出 |
|---|---|---|
| [`motionlab/viz_edit_results.py`](../motionlab/viz_edit_results.py) | `--pairs-json` + GT 动作目录 + 一个或多个生成目录（`--ec-dir`/`--fs-dir`） | `localhost:8766` 交互页；把 GT 上下文拼接到每段生成的 B 区两侧，因此能看到编辑"在原位"的效果 |
| [`common/exp_eval/viz_edit_pairs_review.py`](../common/exp_eval/viz_edit_pairs_review.py) | `--pairs-json` + 仅 GT 动作目录 | `localhost:8767` 交互页，用于在跑模型之前先复核编辑对本身 |

两者唯一差别是是否载入生成结果。

## 渲染 SMPL mesh

| 工具 | 输入 | 输出 | 交互式 |
|---|---|---|---|
| [`common/event_processing/trainfile/tools/serve_smpl_mesh_viewer.py`](../common/event_processing/trainfile/tools/serve_smpl_mesh_viewer.py) | rotroot135 `.npz` + SMPL 模型 | 浏览器 mesh 查看器；帧从页面上直接保存，保存的文件名会记录帧区间 | 是 |
| [`../tools/render_motion.py`](../tools/render_motion.py) | 一个或多个 `--bank NAME=PATH` rotroot135 bank + SMPL 模型 | 每个样本一个 mp4，可选 PNG 关键帧、顶点 `.npz`、叠影 timelapse 单图 | 否 |
| [`common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py`](../common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py) | rotroot135 `.npz` + `--key` + SMPL 模型 | mp4，或 PNG 关键帧（`--save-keyframes`）、骨架叠加、顶点 `.npz` | 否 |

批处理渲染请用 `tools/render_motion.py`；它另有 `--backend skeleton`，渲染 matplotlib 骨架动画，
不需要 SMPL body model。它的 `--export-timelapse` 把上面那个查看器原本只能靠人点击合成按钮才能得到
的叠影单图变成了一条命令——合成规则与文件名约定完全相同，但着色并非逐像素一致。

`render_smpl_mesh_sequence.py` 是原来的单文件实现，因 `serve_smpl_mesh_viewer.py` 从中 import
而原地保留。两者都需要 `pyrender`、`trimesh`、`smplx`。

## 构建可分享的对比 bundle

| 工具 | 输入 | 输出 |
|---|---|---|
| [`../tools/build_mesh_bundle.py`](../tools/build_mesh_bundle.py) | 两个或更多 rotroot135 bank + key 列表 + event cache | `--emit served`：bundle 目录，含 `manifest.json`、`assets/`、`index.html` 与一个小的本地服务脚本。`--emit static`：单个独立 HTML，全部素材内联，可直接邮件发送或作为附件。`--emit both`：两者都出 |

论文 EXP1 的定性对比图正是基于它产出的 bundle 制作的。它的默认 `--out-dir` 与 `manifest.json`
schema 是已发布的论文图契约，不可随意改动——把 manifest 变成论文面板的生成器不在本仓库内。

原来的两个脚本 `export_exp1_mesh_compare_bundle.py` 与 `make_static_mesh_demo_bundle.py` 仍留在
`common/event_processing/trainfile/tools/` 下，且仍可运行。

## 拼接与重渲染已存片段

以下工具只对磁盘上已有的结果操作，**都不跑模型**。

入口是 [`../tools/compose_saved_clips.py`](../tools/compose_saved_clips.py)，每种操作一个子命令：

| 子命令 | 作用 | 原脚本 |
|---|---|---|
| `concat` | 把两段已存片段串联成 chain，对齐根平移并在接缝处做 12 帧平滑 | [`motionlab/chain_concat_raise_sit.py`](../motionlab/chain_concat_raise_sit.py) |
| `blend-parallel` | 把两段已存片段按身体部位融合成一段并行动作（覆写双手通道） | [`motionlab/blend_raise_sit_parallel.py`](../motionlab/blend_raise_sit_parallel.py) |
| `blend-timed` | 同上，但上肢通道只在指定帧窗口内覆写 | [`motionlab/blend_raise_sit_timed.py`](../motionlab/blend_raise_sit_timed.py) |
| `rerender` | 把已存 `.npz` 重新渲染成视频，不重新生成（纯 CPU） | [`motionlab/rerender_from_saved_rotroot135.py`](../motionlab/rerender_from_saved_rotroot135.py) |
| `regen-verify` | 按已保存的获胜 seed 重新生成并校验能复现原结果 | [`motionlab/rerender_custom_single_event_best.py`](../motionlab/rerender_custom_single_event_best.py) |

只有 `regen-verify` 会加载生成器；`blend-parallel` 与 `blend-timed` 只加载 judge，加 `--no-eval`
即可跳过。

它们正是论文框架图素材的制作方式，也可以当作"在完整管线之外做链式拼接与部位融合"的可运行范例。
用哪几段片段、以及全部固定常量（12 帧接缝、覆写窗口、每段占据哪些部位）都来自
[`../tools/figures/framework_figure_spec.json`](../tools/figures/framework_figure_spec.json)，
因此复现已发表的图与合成你自己的片段走同一条代码路径。原脚本仍留在 `motionlab/` 下且仍可运行。

## 会真正跑模型的工具

| 工具 | 作用 | 原脚本 |
|---|---|---|
| [`../tools/figures/gen_single_event_clips.py`](../tools/figures/gen_single_event_clips.py) | 用 Event Baseline 生成一组固定的单 event demo，用 judge 给候选打分，每个实例保留最优 seed | [`motionlab/gen_custom_single_event_demo.py`](../motionlab/gen_custom_single_event_demo.py) |
| [`../tools/compose_saved_clips.py regen-verify`](../tools/compose_saved_clips.py) | 用已保存的获胜 seed 重新生成并校验能复现原结果 | [`motionlab/rerender_custom_single_event_best.py`](../motionlab/rerender_custom_single_event_best.py) |
| [`../tools/figures/vis_semantic_merged_events.py`](../tools/figures/vis_semantic_merged_events.py) | 对一组固定 event 规格并排渲染 GT 与生成结果 | [`motionlab/vis_semantic_merged_events.py`](../motionlab/vis_semantic_merged_events.py) |

它们需要 Event Baseline 的 checkpoint（见 [`../CHECKPOINTS_zh.md`](../CHECKPOINTS_zh.md)）；上一节的
拼接子命令消费的就是它们的产物。`tools/` 下的入口都不复制模型代码——生成、打分与重建全部来自
`motionlab/` 下对应的模块，那里仍是唯一实现，也仍可直接运行。

## 查看 judge 自身的表示

[`common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py)
读的是 judge 的 `motion12` 格式而非 rotroot135，因此它是该表示唯一的查看工具。用
`--results_npz` 指定要查看的 bank。
