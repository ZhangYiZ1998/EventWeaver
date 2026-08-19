# 实验文档索引（论文补充材料）

*[English version: README.md](README.md)*

本目录收录两模型（① event baseline / ③ fullseq baseline）在五个实验上的完整方法、流程与结果记录，供复现论文数值使用。

| 文档 | 内容 |
|---|---|
| [EXP1_event_generation_zh.md](EXP1_event_generation_zh.md) | 实验一：event 级别纯生成 |
| [EXP2_longtext_generation_zh.md](EXP2_longtext_generation_zh.md) | 实验二：长文本 chain 生成 |
| [EXP3_parallel_events_zh.md](EXP3_parallel_events_zh.md) | 实验三：并行事件生成（正式18对 + 自定义demo20两套测试集，含GT构造方法） |
| [EXP4_longtext_edit_zh.md](EXP4_longtext_edit_zh.md) | 实验四：长文本局部编辑 |
| [EXP5_newverb_lora_zh.md](EXP5_newverb_lora_zh.md) | 实验五：新动词 LoRA 学习 |

补充方法论参考文档：

| 文档 | 内容 |
|---|---|
| [judge_event_longtext_eval_system_final_20260618_zh.md](judge_event_longtext_eval_system_final_20260618_zh.md) | judge + part-match 评测体系完整说明 |
| [parallel_event_eval_system_20260618_zh.md](parallel_event_eval_system_20260618_zh.md) | 并行事件评测体系（指标定义、脚本接口） |
| [leg_laterality_regression_head_v1_report_20260616.md](leg_laterality_regression_head_v1_report_20260616.md) | 腿部侧别判定 regression head 设计与验证报告 |

demo20 GT 构造产物（示例，见 EXP3 文档 §B.7）：`demo20_gt_*.{json,npz}`。

MoLingo 相关实验记录见 `../../molingo/docs/`。
