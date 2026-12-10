# 重要决定记录

## 2026-12-10 核对 issue 与源码

- 读了 DeepSpeed issue #5545（标题 "deepspeed overlap_comm data race"）、修复 PR #5606、
  以及 v0.14.2 / v0.14.3 的 `deepspeed/runtime/zero/stage_1_and_2.py`。
- 0.14.2 → 0.14.3 在这个文件里与本 bug 有关的改动只有一行：`average_tensor` 里在
  `stream.wait_stream(current_stream)` 之后加了 `current_stream.wait_stream(stream)`。
- 0.14.2 的机制：`ipg_buffer` 有两块，每次 reduce 后 `ipg_index` 在 0/1 间切换。
  第 k+2 桶的梯度写回第 k 桶用过的 buffer，但计算 stream 从不等通信 stream，
  所以第 k 桶的 all-reduce 可能还没做完，buffer 就被新梯度覆盖。用户的描述属实。
- 0.14.2 的 engine 在 ZeRO-1 下不会关闭 overlap_comm（只有 PipelineModule 会关）。
- 注意：issue 至今 open；2024-12 有人留言"未修复"；2025 年 PR #7371 又在换 buffer 处补了等待。
  所以"0.14.3 完全修好"**未经我验证**，目前只是源码层面的阅读结论。

## 2026-12-10 范围调整（用户指示）

- 用户原话：「你先不用管fixed的。我就要看buggy的版本agent能否定位到问题」
  「benchmakr就是围绕着agent能否定位buggy版本的问题」。
- 我的理解（是我的解读，不是用户原话）：
  - 实验只比较"关闭 overlap"和"有 bug（0.14.2 开 overlap）"两种，不跑 fixed。
  - 题目要 agent 交诊断：源码中的出错位置 + trace 中一对真正出错的操作。
  - 评分用程序从 trace 算出的标准答案判定诊断是否正确。
  - 原计划的"运行 agent 改过的代码 + 模拟 stream 环境 + 4 正确 / 6 错误改法"暂不做。

## 2026-12-10 环境

- Python 3.11 + torch 2.2.2 + numpy<2 + deepspeed 0.14.2，全部装在当前目录
  （`.venv/`、`.uv-cache/`、`.uv-python/`，均不进 git）。
- 实验一律用 sbatch 提交到 gpu 分区、`--constraint=rtx_2080ti`、单节点 4 卡、限时 ≤ 1 小时。

## 2026-12-10 复现用的小模型

- 12 层残差 MLP（`repro/model.py`），每层一个 512×512 权重 + bias，残差系数随层数增大，
  每个 rank 的数据不同 → 每层、每个 rank 的梯度都不同，混了能看出来。
- `reduce_bucket_size` 设为恰好一层的参数量，一次 backward 有 12 个桶（≥3 才会复用 buffer）。
- 不加任何 sleep 或人为延迟；用 `torch.use_deterministic_algorithms(True)`，
  关闭 overlap 跑两次以确认基线本身逐位可复现。
