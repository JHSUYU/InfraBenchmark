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

## 2026-12-10 第 1 步结果（真实 GPU，job 7144124，affogato11，4× RTX 2080 Ti）

- 关闭 overlap 跑两次：最终权重逐位一致。
- 0.14.2 开 overlap 跑三次：三次都与基线不同（权重最大偏差 1.7e-3 / 2.2e-3 / 3.2e-3，
  12/12 层受影响，第 1 步 loss 起就不同），三次之间也互不相同。全程无报错、无人为延迟。
- 环境上的三个坑（都不涉及修改 deepspeed 源码）：uv 的 venv 不带 setuptools；
  deepspeed 0.14.2 在有 GPU 的机器上 import 时会执行 `nvcc -V`，集群没有 nvcc，
  从 NVIDIA 官方 redist 下载 cuda_nvcc 12.1.105（sha256 与官方清单一致）放在 third_party/；
  SGD 需要 `zero_allow_untested_optimizer`。

## 2026-12-10 给 agent 的 trace 只用"生产版"（用户指示）

- 用户原话：「trace你不需要用这种trace。只用生产版本trace即可。这样更合理」。
  "生产版"按用户贴的说明是：只有操作名、stream、时间和等待，再加源码；没有内存地址。
- 我的做法（我的解读）：
  - 录制器仍然录内存地址，但带地址的完整 trace 只留在内部，用来由程序算标准答案
    （哪一对操作访问同一块内存、至少一个写、没有先后保证）。
  - 发给 agent 的 trace 由完整 trace 机械地删字段得到：保留操作名、stream、开始/结束时间、
    event 的 record/wait、host 同步；删除内存地址、代码位置、用户名、主机名、路径。
  - 题目描述如实写成"发现结果异常后，为调试重跑时录的 trace"，不说成线上直接拿到的。

## 2026-12-10 内存地址完全不用（用户指示，覆盖上一条里"内部保留地址"的做法）

- 用户原话：「内存地址完全不需要了。出题我们只用生产版本」。
- 后果：标准答案不能再靠"地址重叠"由程序算出。
- 我的做法（我的解读和技术决定）：
  - 录制器不录地址，改为录"这个操作是从哪一行代码发出的"以及当时 DeepSpeed 的 `ipg_index`
    （用的是第几块梯度 buffer）。这些是内部标签，不进题目（原要求就是 trace 里去掉代码位置）。
  - 标准答案 = 程序根据（内部标签给出的 buffer 归属）+（trace 里 event/wait 给出的先后保证）
    + （实测 GPU 时间）算出，不手写。
  - "哪一行代码读/写哪块 buffer"这张对照表是我按源码写的，有写错的风险。
    job 7144132 是改主意之前提交的，还带地址录制；只把它当一次性核对
    （按标签算 vs 按地址算，结论是否一致），核对后删除地址相关代码。
