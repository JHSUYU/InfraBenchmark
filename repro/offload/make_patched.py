"""Make the library copy with the injected bug of task 3 (ZeRO-2, optimizer offloaded to the CPU, gradient
accumulation).

usage: make_patched.py [--out third_party/offload]   -> OUT/deepspeed/...  and writes repro/offload/injected_bug.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Changes (stage_1_and_2.py):
  0. The public overlap_comm bug (#5545) is FIXED the way upstream fixed it (average_tensor() also makes the
     compute stream wait for the reduction stream), so that it does not mix into this task.
  1. With overlap_comm, the host-to-device copies of the gradients accumulated on the CPU get a stream of their
     own ("so that they do not queue behind the reduction").
  2. accumulate_gradients(): the copy into the shared GPU scratch buffer runs on that stream; the reduction
     stream then waits for it before the add (correct read-after-write).
  3. backward(): the copy stream waits for the compute stream ("the host-side accumulators were written by the
     previous micro-step").
Why this is wrong: every parameter's accumulated gradient goes through the SAME scratch buffer
(temp_grad_buffer_for_gpu_offload, its first numel elements). Nothing makes the copy for the next parameter
wait until the add of the previous one has read the scratch buffer (write-after-read): the copy stream is idle
and runs ahead, the add sits on the reduction stream behind the all-reduce. Whether a copy overtakes an add
depends on the real timing (how long the all-reduce waits for the other ranks).
No sleeps, no artificial delays.
"""
import argparse
import difflib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REL = "runtime/zero/stage_1_and_2.py"

EDITS = [
    # 0. upstream fix of the public bug
    ('''            if not get_accelerator().resolves_data_dependency():
                stream.wait_stream(get_accelerator().current_stream())
''', '''            if not get_accelerator().resolves_data_dependency():
                stream.wait_stream(get_accelerator().current_stream())
                get_accelerator().current_stream().wait_stream(stream)
'''),
    # 1. a copy stream
    ('''            self.temp_grad_buffer_for_gpu_offload = torch.zeros(largest_param_numel,
                                                                device=get_accelerator().current_device_name(),
                                                                dtype=self.dtype)
''', '''            self.temp_grad_buffer_for_gpu_offload = torch.zeros(largest_param_numel,
                                                                device=get_accelerator().current_device_name(),
                                                                dtype=self.dtype)
            # host-to-device copies of the accumulated gradients get a stream of their own, so that they do
            # not queue behind the reduction
            self.offload_copy_stream = get_accelerator().Stream() if self.overlap_comm else None
'''),
    # 2. the copy on that stream, add after waiting for it
    ('''            if not self.fp16_master_weights_and_gradients:
                dest_buffer.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                grad_accum.data.view(-1).add_(dest_buffer)
''', '''            if not self.fp16_master_weights_and_gradients:
                if self.offload_copy_stream is not None:
                    with get_accelerator().stream(self.offload_copy_stream):
                        dest_buffer.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    get_accelerator().current_stream().wait_stream(self.offload_copy_stream)
                else:
                    dest_buffer.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                grad_accum.data.view(-1).add_(dest_buffer)
'''),
    # 3. the copy stream waits for the compute stream at the start of each micro-step
    ('''        self.micro_step_id += 1

        if self.contiguous_gradients:
            self.ipg_buffer = []
''', '''        self.micro_step_id += 1

        if self.cpu_offload and self.offload_copy_stream is not None:
            # the accumulated gradients on the host were written by copies of the previous micro-step
            self.offload_copy_stream.wait_stream(get_accelerator().current_stream())

        if self.contiguous_gradients:
            self.ipg_buffer = []
'''),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--fix-only", action="store_true", help="only change 0 (reference library for comparisons)")
    args = ap.parse_args()
    edits = EDITS[:1] if args.fix_only else EDITS
    args.out = args.out or os.path.join(ROOT, "third_party", "offload_fix" if args.fix_only else "offload")
    src = os.path.dirname(importlib.util.find_spec("deepspeed").origin)
    dst = os.path.join(args.out, "deepspeed")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    old = open(os.path.join(src, REL)).read()
    new = old
    for a, b in edits:
        assert new.count(a) == 1, (new.count(a), a[:80])
        new = new.replace(a, b)
    open(os.path.join(dst, REL), "w").write(new)
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/deepspeed/" + REL,
                                        "b/deepspeed/" + REL))
    if not args.fix_only:
        open(os.path.join(ROOT, "repro", "offload", "injected_bug.patch"), "w").write(diff)
    print(diff)


if __name__ == "__main__":
    main()
