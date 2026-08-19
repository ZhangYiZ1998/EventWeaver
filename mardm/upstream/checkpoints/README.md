# MARDM checkpoint placeholder

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

The exact path of MARDM's trained weights could not be automatically located on the cluster (no
`.tar`/`.pth` file matching the expected naming convention was found on disk). Please manually
confirm the directory containing the training output, and place the real checkpoint here, or set
up a symlink to it.

Reference: `--ckpt_path` (or an equivalent argument) in `evaluation_MARDM.py` / `sample.py` is
used to specify the weights path.
