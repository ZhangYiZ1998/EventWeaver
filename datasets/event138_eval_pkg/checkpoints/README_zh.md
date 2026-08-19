# evaluator checkpoint 占位

*[English version: README.md](README.md)*

本目录需要两个子目录，各含一个 checkpoint：

- `event138_singleevent/eventpair_eval.ckpt` — 单 event 短片段评测器（EXP1/3/4/5 使用）
- `longpair138_norm/longpair_eval.ckpt` — 全序列/长文本评测器（EXP2 使用）

这两个文件与 `datasets/eval138_bundle/checkpoints/` 需要的是同一份，两处各放一份副本即可。

下载地址：https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx 中的 `Legacy_metric_evaluator` 目录。下载后按上述子目录名放置即可，脚本路径无需修改。
