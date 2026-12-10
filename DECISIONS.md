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

## 2026-12-10 标准答案的算法（替换上面"按代码行对照表"的想法）

- 不再用"哪一行代码读/写哪块 buffer"的手写对照表，也不做地址交叉核对。
- 录制器给每次 GPU 内存分配发一个流水号（buffer 编号），每个操作记
  "读/写了几号 buffer 的第几个字节到第几个字节"。输出里没有任何内存地址。
- 检查器（`tracer/check.py`）：同一 buffer 字节范围重叠、至少一个写、且 trace 里的
  event/wait/host 同步推不出先后 → 记为一对。再用实测 GPU 时间标出"后提交的先开始了"的，
  称为 manifested（这次运行里真的乱序了）。
- buffer 编号、代码位置只在内部 trace 里，用于算答案和人工解释；不发给 agent。

## 2026-12-10 第 2、3 步结果（job 7144177，lynx10，4× RTX 2080 Ti，6 步，lr=8）

- 录制不改变基线：关 overlap + 录制 与 关 overlap 不录制，最终权重逐位一致。
- 录制时 bug 照常发生：有 bug + 录制，权重最大偏差 0.110（不录制的那次 0.116）。
- 检查器：关 overlap 四个 rank 都是 0 对；有 bug 四个 rank 分别 732/780/840/888 对，
  其中 manifested 118/329/201/393 对。全部在 ipg_buffer[0]/[1] 上，
  全部是"通信侧操作（div_/all_reduce/copy_）先提交，计算 stream 的 copy_ 后提交"。
- 合并时的核对：GPU 活动未归属 = 0；profiler 的 cudaStreamWaitEvent 次数 − 录制器的 event_wait
  次数 = 168 = 每次 NCCL 通信 2 次 × 84 次（NCCL 库内部的等待，PyTorch 的钩子看不到，
  只涉及 NCCL 自己的 stream）；stream 流水号与 profiler stream id 一一对应。
- 两个特殊情况（都是查清后处理，不是过滤）：
  - `torch.tensor(..., device=cuda)` 的内部构造不通知录制器，只有随后的 `aten::lift_fresh`；
    合并时把无标签的 GPU 活动归到紧随其后的 lift_fresh 上（每个 rank 21 次），其余情况会报告。
  - torch 2.2.2 里 all_reduce 也经过分发器（`c10d::allreduce_`），会重复记录；录制器跳过分发器那条，
    并把通信操作的位置移到"NCCL stream 等完调用方之后、记录结束 event 之前"。
- 每步有 3 次 `aten::copy_`（rank 自己的桶做 `buf.copy_(synced)`，源和目的是同一段内存）
  没有任何 GPU 活动，所以不在 trace 里。

## 2026-12-10 题目设计（tasks/deepspeed-silent-divergence，Harbor 格式）

- agent 看到的（`environment/data/` → 容器内 `/app`）：
  - `logs/reference.log`（关 overlap）、`logs/suspect.log`（有 bug，且就是被录 trace 的那次运行）
  - `trace/rank0..3.jsonl`：生产版 trace，只有操作名、stream、提交/开始/结束时间、内核名、
    event 的 record/wait、host 同步、step 标记。无内存地址、无 buffer 编号、无代码位置。
  - `src/deepspeed/`（安装的 0.14.2 的 527 个 .py，去掉写版本号的那个文件）、`src/train.py`（去掉录制代码）、`src/model.py`
- 题目说明只写症状；程序自动检查说明里没有 race / synchronize / wait_stream / ipg_ 等字样，
  agent 可见文件里没有用户名、主机名、路径、版本号。
- agent 要交 `/app/answer.json`：源文件、函数、被破坏的 buffer 的属性名、trace 里的一对操作（rank + 两个 seq）。
- 评分（`tests/grade.py`，不联网）：四项全对才给 1 分。
  - 操作对必须在 `tests/gold.json` 的 manifested 集合里。gold.json 由 `taskgen/build_task.py`
    调用 `tracer/check.py` 从内部 trace 算出，不是手写。
  - 源码位置是我按源码定的（这部分是人工判断）：文件 `runtime/zero/stage_1_and_2.py`；
    函数接受 `average_tensor`（上游修复所在）、`reduce_independent_p_g_buckets_and_remove_grads`
    （切换 buffer 并写入的地方）、`reduce_ipg_grads`；buffer 为 `ipg_buffer`。
- 用户把范围收窄为"定位"，所以没有做"运行 agent 改过的代码 + 模拟 stream 环境"的评分。

## 2026-12-10 最终录制与验证（job 7144202，affogato11）

- 基线（关 overlap，录制）与不录制的基线逐位一致；有 bug + 录制：权重最大偏差 0.129。
- 检查器：基线 4 个 rank 均 0 对；有 bug 732/780/840/888 对，manifested 12/254/542/255 对。
- manifested 的时间余量最小 515 µs（远大于计时误差）；未 manifested 的最小间隔 47 µs。
- 参考解（`solution/solve.py`）只读 `/app` 下的文件，按"源码里两块 buffer 轮流用 + trace 里的交接点"推出候选对：
  四个 rank 共 896 个候选，全部在 gold 里（0 个误报）；gold 里参考解没列出的 167 对全是
  "通信 stream 上的分段拷贝 vs 计算 stream 的拷贝"，是参考解有意不选的一类。
  这是两条独立路线（内部 buffer 编号 vs 只看可见文件）的交叉验证。
- 评分器测试（`taskgen/test_grader.py`）：6 种应接受、21 种应拒绝，全部判对。
- 已知弱点：
  - 套路猜测"随便一个 all_reduce + 同一步里时间上重叠的后续 copy_"在 rank 1–3 上有 21%–34% 命中率
    （不理解两块 buffer 轮流用也可能蒙对操作对；但还得答对函数和 buffer 名）。
  - 登录节点没有 docker / Harbor，未构建镜像，未用 Harbor 跑参考解。
  - 容器默认可联网，agent 可能搜到上游 issue；是否断网由 `task.toml` 的 network_mode 决定，目前未设。
  - 第 0 步的 NCCL 首次通信特别慢（约 0.3–0.5 秒，真实现象），所以第 0 步错得最厉害；后面各步也有。
  - 只在 2080 Ti、单节点 4 卡、这一个小模型上录过。

## 复现命令

    sbatch repro/step1.sbatch                         # 第 1 步：关 overlap ×2，有 bug ×3
    OUT=runs/final sbatch --export=ALL,OUT=runs/final --output=runs/final/slurm-%j.out repro/step2.sbatch
    python tracer/join.py runs/final/buggy_traced/trace   # 合并（off_traced 同理）
    python tracer/check.py runs/final/buggy_traced/trace/rank1.trace.json
    python taskgen/build_task.py                      # 生成 tasks/deepspeed-silent-divergence
    python taskgen/test_grader.py                     # 测评分器
    python tracer/test_check.py                       # 检查器单元测试（手写小例子，非 GPU trace）

## 试做（pilot）：让一个 agent 实际做一次题（2026-12-10）

用户同意后做的，一共启动了两次子 agent：

1. 第一次用 Fable 5.2：一启动就被系统安全检查拦下（`reasoning_extraction`），
   没有开始做题，没有答案。我判断原因是我在指令末尾要求它"按时间顺序讲怎么想的"。
   这是我指令的问题，不是题目的问题。
2. 第二次按用户指示用 Claude Opus 5.5，去掉了"讲推理过程"的要求，其余不变。
   - 结果：评分器接受（4 项全对）。答案在 `runs/pilot1/answer.json`，
     评分输出在 `runs/pilot1/grade_output.json`。
   - 用时约 3 分 44 秒，约 11.3 万 token，28 次工具调用。
   - 它选的是 rank 1 第 0 步的 (102, 123)：all_reduce 与后来的 copy_。
   - 它自己列了 570 个"后写的先执行完"的候选对：467 个在标准答案里，
     103 个不在。我逐类核对了这 103 个，标准答案是对的：
     28 个的第一个操作是 `aten::empty`（写的是 `grads_in_partition`，不是 ipg_buffer）；
     75 个是 reduction stream 上的 `copy_` 与后来的写入，同一块 buffer 但字节范围不重叠
     （一个读 bias 那 2048 字节，另一个写 weight 那段）。
   - 隔离只靠指令。我事后扫了它全部 28 次工具调用的参数：没有沙箱目录以外的路径，
     没有联网命令。这只是字符串检查，不是硬隔离。
   - 它自述：原因是从给的文件推出来的；另外"模糊记得上游后来在这里加过等待"，
     说没有用它。这一点无法核实。

只有 1 次、1 个模型，不能当成通过率。

根据它的反馈改了 trace README 两处（只是把话说清楚，标准答案没变，
评分器测试重跑仍是 6 接受 / 21 拒绝全部判对）：
- 说明 `sync_*` 记录的 `t_us` 是主机发起调用的时刻。
- 说明 PyTorch 给通信用的那条 stream 在 trace 里，NCCL 库内部自己建的不在。

没有改的：源码里那句真实的上游注释
"Use double buffers to avoid data access conflict when overlap_comm is enabled"
（它说这句直接指向问题所在）。源码按原样提供，不改。
