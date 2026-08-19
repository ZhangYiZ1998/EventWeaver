# MARDM checkpoint 占位

*[English version: README.md](README.md)*

未能在集群上自动定位到 MARDM 已训练权重的确切路径（未在磁盘上找到符合命名习惯的
`.tar`/`.pth` 文件）。请手动确认训练输出所在目录，并在此处放置真实 checkpoint 或建立软链接。

参考：`evaluation_MARDM.py` / `sample.py` 里的 `--ckpt_path`（或等价参数）用于指定权重路径。
