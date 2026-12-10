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

## 复现命令（第 1 版，文件已删，仅作记录）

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

## 题目第 2 版：按用户选的 A、B、C 加难（2026-12-10）

用户原话："好，继续用A,B,C。" 第 1 版题目（指出 trace 里一对操作）保留在 git 提交 `c790ba5`。

三项改动：

- **A（问法）**：不再问"指出一对操作"，改为：指定一个 rank 和一步，对模型 24 个参数张量逐个回答
  "这个 rank 这一步交出去参加平均的到底是什么"——某一层的梯度（填层号）、肯定不是任何一层的梯度
  （填 `other`）、或录制的时间不足以判断（填 `unknown`）。
- **B（不说开关）**：题面不再提 `overlap_comm`，只说"同一条命令跑两次结果不同"。给的两份日志都是
  有 bug 配置的运行（run A 不带录制，run B 带录制）。不再给"关掉 overlap"的参考日志。
  日志第一行和 `train.py` 里仍然有这个配置项（它们是真实的运行产物，没有改）。
- **C（去掉第 0 步）**：给 agent 的 trace 从第 1 步的 `step_begin` 开始，之前的记录全部去掉，
  `seq` 和时间重新从 0 计。题面和 README 都写明了这一点。去掉后没有悬空的等待
  （构建时检查：留下的每个 event_wait 对应的 event_record 都在留下的部分里）。

### 重新录制（job 7144639，affogato11，4× RTX 2080 Ti，8 步，lr 8）

- off_traced 与 off_plain 逐位一致；buggy_plain 偏差 0.101，buggy_traced 0.133，buggy_validate 0.136。
- 三次带录制的运行 join 报告：anomalies {}，无未归属 GPU 活动，每次通信差 2.0（NCCL 内部）。
- 检查器（成对冲突）：off 0/0/0/0；buggy 976/1040/1120/1184 对，实测乱序 215/338/605/185。
- 录制程序新增两个**只在内部用**的字段：每次梯度拷贝对应哪个参数（取自 DeepSpeed 自己的局部变量
  `param`），每次通信对应桶里哪些参数（取自 DeepSpeed 自己的 `params_in_ipg_bucket`）。不发给 agent。

### 标准答案怎么算（`tracer/contrib.py`），以及我第一次算错了

对每个（rank、步、张量 T），看 T 所在桶做通信时，buffer 里 T 那段字节最后是被谁写的：

- 最后写入者是 T 自己的拷贝 → 交出的是自己的梯度（own）
- 最后写入者是另一个参数 P 的拷贝 → 交出的是 P 的梯度（replaced）
- 最后写入者是**另一次通信**（div_ 和 all_reduce 都是原地写回 buffer）→ 交出的是之前某个桶
  已经平均过的结果，不是任何一层的梯度（stale，对应答案里的 `other`）
- 有写入者和这次通信在时间上重叠，或最后写入者和别的写入者重叠 → 判不出（indeterminate，不计分）

**第一次我只考虑了"后面的拷贝覆盖"，漏了"前一次通信的结果原地写回"。** 这是数值验证发现的：
专门跑了一次 buggy_validate（带录制，另外把每个 rank 每步自己算的梯度和最终得到的平均梯度存下来），
用"程序判定的来源"去预测平均梯度，再和 GPU 实际算出的值比较。

- 第一版判定：74 个可预测的张量里只有 12 个对上。
- 改正后（`tracer/validate_contrib.py`）：192 个张量里 24 个可以预测，24 个全部对上，
  最大相对误差 2e-7；其中 23 个用"没出错"的假设是对不上的（即确实验证了出错的情形，
  包括 11 个含 replaced、12 个含 stale 的组合）。
- 其余 168 个没法预测，是因为 4 个 rank 里至少有一个是 indeterminate，或 stale 的来源本身未知。
  所以验证覆盖面只有 24/192。
- 这个数值验证是在 buggy_validate 这次运行上做的，**不是**出题用的 buggy_traced（出题那次没有存梯度，
  因为存梯度会多出 GPU 拷贝）。验证的是判定方法，不是出题那次运行的每一个答案。
- 这也说明第 1 版试做时 agent 的解释（"all_reduce 加的是 block 8 的梯度"）以及我当时的理解，在数据层面
  不完全对：第 0 步里那次通信读到的其实是更后面的拷贝，后续的桶读到的是之前通信写回的结果。
  第 1 版的评分（成对冲突）不受影响，受影响的只是文字解释。

### 出的是哪一问

由 `build_task.py` 里的固定规则选（不是手挑）：在第 1 步以后、所有计分项的时间余量都 ≥ 50 微秒的
（rank, 步）里，取答案种类最多的；并列时取替换距离种类多的、计分项多的、rank 小的、步小的。
选出来是 **rank 2、第 4 步**：24 个张量里 8 个是层号（都被换成了别的层：10←8, 9←7, 6.weight←2,
5←1, 4.weight←0）、8 个是 `other`（层 0–3）、8 个不计分。计分项最小时间余量 1510 微秒。

### 评分（`tests/grade.py`）

源文件、函数（仍接受那 3 个）、buffer 名都对，并且 16 个计分张量全部答对，才得分。
不计分的 8 个填什么合法值都行，但 24 个都必须出现且取值合法。没有部分得分
（输出里记了答对几项，只用于分析）。

### 核对

- 参考解（`solution/solve.py`，只读 agent 能看到的文件）在可见数据的副本上运行，答案被接受。
- 构建时把参考解对所有 rank、所有给出的步都跑一遍，与 `contrib.py`（用内部信息）逐项比较：
  672 项全部一致（其中 446 项是确定的）。两条路线信息来源不同：一个用内部 buffer 流水号和参数名，
  一个只用操作名、stream、时间和等待。
- `taskgen/test_grader.py`：7 个应接受、43 个应拒绝，全部判对。应拒绝的包括：全填自己的层、
  全填 unknown、全填 other、"只看后面的拷贝、不管写回"的错误模型、别的 rank 的正确答案、
  16 个计分项逐个改错一项。
- 基线（off_traced）用 `contrib.py` 跑：4 个 rank 各 192 项全是 own。

### 已知弱点 / 没验证的

- 第 2 版**还没有任何 agent 做过**，难度未知；可能过难（要全对 16 项，且要想到"通信结果原地写回"）。
- 问法本身是提示：题面等于告诉 agent"交出去的梯度可能是别的层的，甚至不是梯度"。这是 A 的代价。
- 参考解里"桶里先拷 bias 再拷 weight"是读代码推出来的结论，agent 也要自己推；trace 里没有字节大小。
- `other` 的判定依据是"最后写入者是另一次通信"，数值验证里含 stale 的 12 个组合全部对上，
  但样本就这么多。
- Docker 镜像没构建，Harbor 没实际跑（登录节点没有 docker）。
- 修复版本仍然没跑（用户指示）。

## 第 2 版试做（2026-12-10）

用户同意后，用 Claude Opus 5.5 对第 2 版试做 1 次（只给可见文件，靠指令隔离）。

- 结果：评分器接受，16 个计分项全对。答案和评分输出在 `runs/pilot2/`。
- 用时约 8 分 53 秒，约 14.5 万 token（第 1 版是 3 分 44 秒、11.3 万 token）。
- 它想到了"通信结果原地写回"这一层（层 0–3 填了 `other`），也推出了"桶里先 bias 后 weight"。
- 它还做了我没做的一步：用各 rank 通信结束的时刻把 4 个文件的时钟对齐，从而对 6 个不计分的张量
  也给了确定答案（7→3、8→4、11→9）。这 6 项标准答案里是"判不出"，所以没计分，我也无法核实对错。
- 它自述：原因从文件推出；同时"凭一般知识知道 ZeRO-1/2 的 overlap_comm 双 buffer 是已知的竞争问题"。
  也就是说 B（不说开关）对已经知道这个 bug 的模型作用有限。
- 事后扫了它全部工具调用的参数：没有沙箱目录以外的路径，没有联网命令（只是字符串检查）。
- 根据它的反馈在 trace README 里加了一句"各文件时间零点不同，不能直接比较"。标准答案没变，
  评分器测试重跑仍是 7 接受 / 43 拒绝全部判对。

结论：两版各只有 1 次、同一个模型，都通过了。A、B、C 让用时翻了一倍多，但没有难住 Opus 5.5。

## 题目第 3 版：换成各层大小不一的模型（用户选的选项 E，2026-12-10）

用户同意用选项 E（"层大小不一、一个桶装多层"）。做完后用户说"这个题我觉得对 agent 够难"，
所以不再往上加难度，按这一版收尾。

### 模型和桶

- `repro/model.py` 换成 `MixedMLP`：输入层 160→320；6 个残差块，中间宽度分别是
  128、640、256、896、192、448，每块还有一个缩放向量 gamma；输出层 320→48。
  共 34 个参数张量、1,711,728 个数。旧模型改名 `repro/model_stack.py`（只给第 1、2 版用）。
- `reduce_bucket_size` = 150,000，学习率 0.5，8 步，其余同前。
- 一次反向传播分成 13 个桶：桶和层不对应（一个桶跨两层、一层拆到两个桶），桶大小从 640 到 144,000；
  有 4 个参数比桶还大（块 1、块 3 的两个 weight），它们不进 buffer、在自己的梯度内存里原地通信，
  但 buffer 的 A/B 轮换照样前进一拍。
- 另一个坑：`model.parameters()` 的顺序是每块先 gamma、再 fc1、fc2（模块自己的参数排在子模块前面），
  这决定了每个参数归哪张卡，也就决定了通信怎么切片。

### 录制程序的改动：记下"哪些 buffer 用过同一块内存"

- 原来 buffer 用"每次分配一个流水号"标识，看不出"一块内存释放后又被别的张量占用"。
- 现在录制程序在保存时把内存有重叠的 buffer 归成一个"区域"，只写区域号和区域内的相对偏移，
  **仍然不写任何地址**。`join.py`、`check.py`、`replay.py` 都改成按区域工作。
- 这些都是内部信息，不给 agent。给 agent 的 trace 字段和第 2 版完全一样。

### 标准答案的算法：`tracer/replay.py`（逐元素重放）

- 把一步里所有和梯度汇总有关的 GPU 操作按实际执行时间排好，逐元素记录每个位置现在放的是什么：
  某个参数的梯度（除过几次）、某次通信的结果、刚分配没写过、别的无关操作写的、不知道。
- 没有先后保证、又在 50 微秒内挨着的两个操作，重叠的元素记"不知道"。
- 每个参数的状态：交给通信的每个元素都是"自己的梯度、正好除过一次" → intact；
  有元素肯定不是 → corrupted；否则 → unknown。

### 数值验证（在 `runs/v3/buggy_validate`，作业 7144750）

- 预测了 13,407,280 个数（共 13,693,824），**全部**和 GPU 实际算出的平均梯度一致（最大相对误差 1.2e-7）。
  其中 815,934 个是"和正确运行不同"的值，也全部对上。296 个（卡×步×参数）里 256 个能整个预测，256 个全对，0 个不符。
- 时间阈值换成 0 和 500 微秒重做：同样 0 个不符。
- 旧录制（第 2 版）上回归：2,628,608 个预测全对；基线（关掉开关）全部 intact。
- 和以前一样：验证的是方法，用的是另一次运行，不是出题那次运行的每个答案。

### 过程中出的错（如实记录）

1. **第一次验证有 24 个张量对不上**，全是比桶大的参数。原因：它们的梯度内存在通信还排着队时就被释放、
   又被后面的操作占用。加了"内存区域"后降到 8 个。
2. **剩下 8 个不符是我的验证工具自己被这个 bug 弄坏了**：我存"各卡自己的梯度"用的是临时分配的副本，
   副本正好占用了刚释放的梯度内存，随后被排队中的通信结果写坏。发现方法：批大小是 8，梯度矩阵的秩
   不可能超过 8，而存下来的"参考梯度"秩超过了 8。改成训练开始前一次性分配好存放空间后，0 个不符。
   现在验证时会检查这个秩（结果是 8）。
3. 中途一条组合命令里前半失败、后半照常执行，误交了作业 7144711（6 秒后我自己取消），只覆盖了一个 stdout 文件。
   之后全部重录，旧结果已删。
4. 作业：7144700、7144713（已作废）；**最终用的是 7144727**（off_plain、buggy_plain、off_traced、buggy_traced）
   **和 7144750**（buggy_validate）。

### 最终录制的结果（作业 7144727，4 张 RTX 2080 Ti）

- off_traced 和 off_plain 逐位相同。
- buggy_plain / buggy_traced / buggy_validate 最终权重和基线的最大差：5.12e-2 / 4.18e-2 / 1.85e-2；
  34 个张量全部不同；第 1 步的 loss 就开始不同。
- 检查器：基线 4 张卡都是 0 对冲突；buggy_traced 是 720 / 800 / 712 / 1080 对，其中真的撞上的 160 / 220 / 286 / 4。
- 重放（buggy_traced，每张卡 272 项，intact / corrupted / unknown）：
  185/61/26、146/77/49、95/123/54、269/3/0。"无关操作写入"为 0 次。
- 损坏的种类都出现了：别的参数的梯度、自己的梯度但除了两次（或没除）、之前某次通信的结果。

### 关于"比桶大的参数"的发现和处理

- 这是和 buffer 轮换不同的第二种出错方式：梯度内存被释放后重用，而排队的操作还没执行。
  在带验证的运行里真的发生过（见上面 1、2）。**在出题那次运行里录制程序没有看到这种重用**，所以这 4 个参数
  的标准答案是 intact。
- 但 agent 拿到的文件里看不出内存有没有被重用，所以答 unknown 也讲得通。评分时这 4 个参数
  **intact 和 unknown 都算对**，corrupted 算错。
- 没验证的地方：录制程序只能看到"被记录的操作碰过的内存"。没被记录的写入（如果有）它看不到。

### 问法和评分

- 仍然要答源文件、函数、buffer 名（标准同第 2 版）。
- 表格换成 `handed_over`：34 个参数各填 intact / corrupted / unknown。
- 只有在时间阈值取 0、50、500 微秒时状态都一样且确定的参数才计分（答案不依赖"多近算同时"）。
- 选题规则（程序定的）：第 1 步以后，取"必须答 intact 的个数"和"必须答 corrupted 的个数"中较小者最大的
  （rank, 步），并列取计分项多、rank 小、步小的。选出 **rank 0、第 2 步**：20 个 intact、10 个 corrupted、
  4 个 intact 或 unknown，34 个全部计分。
- 没有部分得分。

### 核对

- 参考解（`solution/solve.py`，只读 agent 能看到的文件，只用标准库）走题目自己的脚本：被接受，34/34。
- 构建时参考解对 4 张卡 × 7 步 × 34 个参数 × 3 种阈值 = 2856 项和 `replay.py` 逐项比较：**全部一致**。
  两条路线来源不同：一个用内部的内存区域和参数名，一个只用操作名、stream、时间、等待，
  加上从源码推出的桶划分。参考解里还断言每个桶的"梯度拷贝次数""分区拷贝次数"和推出的划分一致，
  所有卡、所有步都成立。
- `taskgen/test_grader.py`：6 个应接受、64 个应拒绝，全部判对。应拒绝的包括：全填 intact / corrupted / unknown、
  "大参数不让 buffer 轮换"的错误模型、"只算梯度互相覆盖、不算晚到的除法和结果"的错误模型、
  其它卡或其它步的正确答案（9 个）、30 个计分项逐个翻转。
- `tracer/test_check.py` 18 个用例仍全部通过。
- 可见文件泄漏检查通过（题面不出现 race、stream、bucket、overlap 等词；trace 里没有内部字段）。

### 没验证 / 已知弱点

- **第 3 版还没有任何 agent 做过**，难度是推测。再做试做要花 token，需要用户同意。
- Docker 镜像没构建，Harbor 没实际跑（登录节点没有 docker）。
- 修复版本没跑（用户指示）。
- 给 agent 的时间四舍五入到 0.1 微秒；参考解用的就是这份，和内部结果一致，但别的阈值下没逐一试。
- `tracer/contrib.py`、`validate_contrib.py` 是第 2 版的工具，只能读第 2 版的 trace；
  `build_task.py` 现在只生成第 3 版（第 2 版在提交 a2abdd6）。

## 第 3 版试做（2026-12-10）

用户同意后，用 Claude Opus 5.5 对第 3 版试做 1 次（只给可见文件，靠指令隔离，不联网）。

- 结果：评分器**接受**，34 个计分项全对（24 个 intact、10 个 corrupted、0 个 unknown；4 个大参数它填了 intact）。
  函数填的是 `reduce_independent_p_g_buckets_and_remove_grads`（3 个可接受函数之一）。
  答案、评分输出、它写的脚本在 `runs/pilot3/`。
- 用时约 10 分 31 秒，约 18.5 万 token，41 次工具调用（第 2 版：8 分 53 秒、14.5 万；第 1 版：3 分 44 秒、11.3 万）。
- 它自己推出了桶划分、"大参数也让 buffer 轮换"、每张卡的分区，并逐元素重放了 buffer；
  它说自己的模型对所有卡、第 1–7 步的操作序列都对得上。
- 事后扫了它全部工具调用的参数：没有沙箱目录以外的路径，没有联网命令（只是字符串检查，不是系统级隔离）。
- 它自述：用了 PyTorch/CUDA 的一般知识，对 DeepSpeed 的 ZeRO 代码"大致熟悉"，答案是从给的源码和 trace 推的。

### 试做暴露的两个设计问题（都没改）

1. **日志泄露了参数顺序**：`run_a.log` / `run_b.log` 末尾的 `final <参数名> sha` 是按 `model.parameters()`
   顺序打印的。"每块先 gamma"这个坑等于被日志直接告诉了。
2. **有 1 个计分项靠"合理假设"**：`blocks.2.fc2` 的 bias 和 weight 在同一个桶里，trace 里看不出谁先拷。
   agent 按其它 8 层的规律（bias 先）假设，答对了。标准答案（用内部信息）确认是 bias 先。
   如果假设反了，`blocks.2.fc2.bias` 会答成 intact 而被判错。这一项严格说不能只从 trace 证明。

结论：三版各 1 次、同一个模型，全部通过。第 3 版让用时和 token 又多了约两三成，但没有难住 Opus 5.5。
样本只有 1 次，说明不了通过率。

## 题目第 4 版：用户选的 H、I、J、K、L、M 全部用上（2026-12-10）

用户在第 3 版通过后要求加难，并要求"之前的版本全部删除"。任务目录改名为 `tasks/silent-divergence`
（名字里不再有库名）。第 1–3 版的文件用 `git rm` 删除，仍在历史里（提交 `2da5105`、`13df47e`）。

### 改了什么

| 选项 | 做法 |
|---|---|
| K 真实模型 | `repro/model.py` 换成小 Transformer 语言模型 `TinyLM`：6 层、宽 256、4 头注意力、LayerNorm、词表 4096，输出层和词嵌入共享权重。77 个参数张量，共 5,799,936 个数（用户要求至少几 M；第一稿是 0.93M，已放大重录）。 |
| I 全部卡和步 | 不再只问一张卡一步。问题分布在 4 张卡 × 所有"完整在 trace 里"的步（见下面"问法"）。 |
| H 最终结果 | 多一张表 `applied`：每步每个参数最终用上的平均梯度 correct / wrong / unknown。 |
| M 无步标记、从中间开始 | trace 里删掉 `step_begin`；每张卡的文件从第 1 步中间开始（分别在第 5、17、11、24 个桶交出之后），四张卡切点不同。完整的步是 2–7，共 6 步。 |
| L 改名 | `taskgen/disguise.py` 把库改名成 `fleetrain`（644 个标识符、文件名、配置项、日志用词），去掉版权头、链接、issue 号。只发运行时实际加载的 477 个 `.py`。 |
| J 两个漏洞 | (1) 日志末尾的 `final <名字> sha` 改成按名字排序，不再泄露参数顺序。(2) 构建时自动找"trace 排除不了的其它梯度顺序"，答案因此不同的项不计分。 |

改名对照（标准答案接受的是新名字）：`stage_1_and_2.py`→`fleetrain/runtime/shard/flat_optimizer.py`，
`average_tensor`→`sync_flat_grads`，`reduce_independent_p_g_buckets_and_remove_grads`→`push_grad_to_queue`，
`reduce_ipg_grads`→`flush_grad_queue`，`ipg_buffer`→`grad_queue_buffers`，`overlap_comm`→`async_grad_sync`，
`reduce_bucket_size`→`sync_chunk_numel`。

### 桶大小的选择，以及一个重要发现

- 第一稿（0.93M 模型）用桶 60000 时，有 9 个参数比桶大。作业 7144838 的结果：不带录制的那次从第 5 步起
  全部权重变成 NaN；重放发现 133 次"无关操作写进了还在被通信使用的内存"；数值验证 10 个张量对不上。
- 原因：比桶大的参数不进 buffer，直接在自己的梯度内存里做除法和通信；这块内存在排队的操作还没执行时
  就被释放并被后面的计算重新使用（释放后使用）。这是同一个 bug 的第二种表现，**在只有操作名和时间的
  trace 里完全看不出来**，我的重放也没完整建模。这样出题不公平。
- 处理：选桶大小让"比桶大的参数"只剩共享的词表权重，且它是每步最后一个桶。0.93M 模型用 66000，
  现在的 5.8M 模型用 **262144**（正好等于最大的普通权重矩阵；代码判断用的是"大于"，所以它们不算超大）。
  构建脚本断言"无关写入"为 0，否则不出题。证据留在 `runs/v4_bucket60000_notes/`。
- 代价：第 3 版里"超大参数也让 buffer 轮换一次"的坑，现在只出现在每步最后，基本不起作用了。

每步 32 个桶：4 个参数、1 个 262144 的矩阵、1 个 1024 的向量……（见 `taskgen/static/solution/solve.py` 的 `layout`）。

### 录制（作业 7144912，4× RTX 2080 Ti，8 步，lr 0.5，无人为延迟）

- 5 次运行全部退出码 0。关掉 `overlap_comm`：带录制和不带录制**逐位一致**（final loss 8.420615196）。
- 打开后三次都算错：与正确运行的最大权重差 2.56e-2 / 4.04e-2 / 4.16e-2，77/77 个张量不同，第 1 步 loss 就不同。
- 合并：4 张卡 × 3 次都 `anomalies: {}`。检查器：关掉时 0 对冲突；打开时每张卡 8296 / 8688 / 9976 / 11024 对
  （其中时间上确实重叠的 52 / 3658 / 2742 / 3847）。
- 重放：关掉时全部 intact；打开时 intact/unknown/corrupted：卡0 586/20/10，卡1 89/168/359，卡2 154/158/304，
  卡3 117/182/317；无关写入 `{}`。

### 数值验证（`runs/v4/buggy_validate`，把 GPU 上真实的梯度存下来对比）

- 进 buffer 的参数：预测了 12,046,848 个数，全部和实际一致（其中 11,477,740 个与正确运行不同，也全部一致）。
- `applied`：608 个张量里判 correct 45 个（全部等于真平均）、判 wrong 403 个（全部不等）、unknown 160 个。
- 词表权重（在自己内存里处理）：8 个张量、8,388,608 个数全部一致。
- 对不上的张量：**0**。阈值换成 0 和 500 微秒也是 0（报告在 `validate_report_gap0.json`、`_gap500.json`）。

### 问法：只问 50 个计分项（用户决定）

第一稿要答全部 4 张卡 × 6 步 × 77 个参数（加最终结果共 2310 项，其中 1790 项计分）。用户认为太多，要求减到 50 项。

- `environment/data/questions.json` 列出 56 项：
  - `handed_over` 44 项：每张卡 5 个 intact、5 个 corrupted（共 40 个计分）+ 每张卡 1 个 trace 定不了的（不计分）。
  - `applied` 12 项：5 个 correct、5 个 wrong（共 10 个计分）+ 2 个定不了的。
- 挑选由 `build_task.py` 的 `choose_questions()` 做（固定随机种子 4）：只挑确定的项；不挑"在所有计分项里
  永远是同一个值"的参数；尽量分散到不同的步和不同的参数。
- 留 6 个定不了的项，是为了让 "unknown" 仍是需要判断的选项。
- 答案格式改成列表：`{"rank":…, "step":…, "tensor":…, "value":…}`。
- 代价：题目里出现了步号 2–7，等于告诉 agent 哪些步是完整的（M 的一小部分被削弱）。
  `applied` 里 5 个 correct 全在第 3 步（别的步没有"有时对有时错"的参数是对的）。

### 标准答案和评分

- 标准答案由 `tracer/replay.py` 从内部 trace 算。一项只有在 0 / 50 / 500 微秒三个阈值下结果相同且确定时才算"确定"。
- trace 排除不了的顺序只有一种（LayerNorm 的 weight 和 bias 谁先），受影响的 18 项当作不确定。
- 全部 2310 项里：`handed_over` 729 intact、710 corrupted、409 不确定；`applied` 313 wrong、38 correct、111 不确定
  （存在 `tests/gold_all_entries.json`，只给出题人测试用，评分不用）。
- 评分：根因（文件、3 个可接受函数之一、缓冲区）+ 50 个计分项全对才接受。输出里有每张表答对多少项。
  我向用户建议过改成部分分，用户没有决定；现在是全对才得分。
- 错误做法在 50 项里能答对多少：全填同一个值 25；"只有一个缓冲区"36；"只算梯度互相覆盖"35；
  步号错一步 21–22；卡号弄混 26。如果改部分分，要扣掉这个基线。

### 核对

- 参考解答（只读 agent 可见的文件，纯标准库）对比 `tracer/replay.py`：3 个阈值 × 2310 项 = 6930 项全部一致；
  经题目自己的评分脚本：接受，40/40、10/10。
- `taskgen/test_grader.py`：7 个应接受、30 + 100 个应拒绝，全部判对（100 = 每个计分项单独改错两种方式）。
- `taskgen/test_disguise.py` 18/18；`tracer/test_check.py` ALL PASSED。
- 改名后的库在 CPU、单进程上跑 2 步，loss 和调用次数与原库逐位相同（子 agent 做的测试，没有在 GPU 上跑改名后的库）。

### 如实记录的问题

- **H 没有增加多少难度**：在全部确定的项上，"applied 是 wrong"恰好等于"至少一张卡交出去的是 corrupted"。
- 我测试参考解答时，它把 `answer.json` 写进了题目的数据目录（agent 可见）。约 1 分钟后发现并删除；
  `test_grader.py` 现在断言数据目录里只有 `logs`、`questions.json`、`src`、`trace`。
- 写改名工具的子 agent 在项目目录外留下了东西：`~/.cache/torch_extensions/py311_cu121/deepspeed_shm_comm/`
  （空目录）和 `~/.triton/autotune/` 下两个被重写的缓存文件。按"不删除目录外文件"的规则没有动。
- 改名的弱点：注释和文档字符串原样保留，代码结构、常量、`stage 1`、`reduce_scatter` 等名字没变，
  熟悉原库的模型仍可能认出来。改名只能挡住"按名字想起 bug 报告"。
- 许可：原库是 Apache-2.0。改名后的源码去掉了版权头，来源说明放在 `tasks/silent-divergence/NOTICE_upstream.txt`
  （agent 看不到）。只在本地私用没问题；如果要分发这道题，需要先处理这一点。

### 没验证

- **第 4 版没有任何 agent 做过**，难度是推测（前三版我每次都高估了）。试做要花 token，需要用户同意。
- Docker 镜像没构建，Harbor 没实际跑（登录节点没有 docker）。
- 修复版本没跑（用户指示）。
- 只有 1 次录制、1 道题。
