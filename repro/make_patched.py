"""Make the copy of the library with the INJECTED bug (task version 7).

usage: make_patched.py [--out third_party/injected_v8]     -> OUT/deepspeed/...  and prints the diff

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all. The copy
differs from the installed library only in deepspeed/runtime/zero/stage_1_and_2.py; the diff is kept in
repro/injected_bug.patch.

This bug does NOT exist upstream. It was written for the benchmark. No single changed line is wrong by
itself, and the text of the library never shows two buckets sharing memory: the sharing is done by
PyTorch's CUDA memory pool (unmodified PyTorch 2.2.2, documented behaviour, see repro/probe/).

Changes (all with overlap_comm; without it the bucket buffer is handled as before):
  1. The public bug (#5545) is FIXED the way upstream fixed it: average_tensor() also makes the compute
     stream wait for the reduction stream.
  2. "One buffer per bucket" instead of two buffers that take turns:
       a. backward() no longer allocates the two buffers;
       b. the routine that collects gradients takes a new buffer (torch.empty) when a bucket starts;
       c. reduce_ipg_grads() gives the buffer up after the hand-off to the reduction stream;
       d. the caller no longer switches between two buffers.
  3. ZeRO-1: the gradient of a parameter that another rank owns is released right after the hand-off (the
     library already does this for ZeRO-2). Before, these gradients stayed until the next step - and each of
     them is a view of the bucket buffer, i.e. it kept the buffer's memory alive.
Why this is wrong: after (2c) and (3) nothing in Python refers to the buffer any more, while the reduction
stream still has its work on that buffer queued. PyTorch returns the memory to its pool at once (the pool
does not know about queued work of other streams), and the torch.empty of the next bucket (2b: same size,
same stream) gets the very same memory. The gradient copies of bucket j+1 are ordered only after the
reduction of bucket j-1, so they race with the reduction of bucket j in the same memory.
A further PyTorch behaviour decides WHICH buckets are exposed: ProcessGroupNCCL registers the memory it
reduces in place with the pool (recordStream), which delays its reuse until the collective has finished.
A bucket whose slices go through torch.cat is reduced in a temporary, so its own buffer is not protected.
No sleeps, no artificial delays: whether and where this goes wrong depends on the real timing on the GPUs.
(Version 6 - a second buffer switch - is in git history, commit 404bac2.)
"""
import argparse
import difflib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join("runtime", "zero", "stage_1_and_2.py")

EDITS = [
    # (1) upstream's fix of the public bug
    ('''            if not get_accelerator().resolves_data_dependency():
                stream.wait_stream(get_accelerator().current_stream())
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            if not self.reduce_scatter:
''', '''            if not get_accelerator().resolves_data_dependency():
                stream.wait_stream(get_accelerator().current_stream())
                get_accelerator().current_stream().wait_stream(stream)
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            if not self.reduce_scatter:
'''),
    # (2a) backward(): no fixed pair of buffers
    ('''            # Use double buffers to avoid data access conflict when overlap_comm is enabled.
            if self.overlap_comm:
                buf_1 = torch.empty(int(self.reduce_bucket_size),
                                    dtype=self.dtype,
                                    device=get_accelerator().current_device_name())
                self.ipg_buffer.append(buf_1)
            self.ipg_index = 0

        if self.custom_loss_scaler:
''', '''            # With overlap_comm a bucket is never collected in a buffer that was handed to the
            # reduction stream: every bucket gets a buffer of its own (see reduce_ipg_grads).
            self.ipg_index = 0

        if self.custom_loss_scaler:
'''),
    # (2d) the caller does not switch between two buffers any more
    ('''            self.reduce_ipg_grads()
            if self.contiguous_gradients and self.overlap_comm:
                # Swap ipg_index between 0 and 1
                self.ipg_index = 1 - self.ipg_index
            self.report_ipg_memory_usage''', '''            self.reduce_ipg_grads()
            self.report_ipg_memory_usage'''),
    # (2b) a new buffer when a bucket starts
    ('''                # keeping the gradients contiguous to prevent memory fragmentation, and avoid flattening
                new_grad_tensor = self.ipg_buffer[self.ipg_index].narrow(0, self.elements_in_ipg_bucket, param.numel())
''', '''                # keeping the gradients contiguous to prevent memory fragmentation, and avoid flattening
                if len(self.ipg_buffer) == 0:
                    self.ipg_buffer.append(
                        torch.empty(int(self.reduce_bucket_size),
                                    dtype=self.dtype,
                                    device=get_accelerator().current_device_name()))
                new_grad_tensor = self.ipg_buffer[self.ipg_index].narrow(0, self.elements_in_ipg_bucket, param.numel())
'''),
    # (3) ZeRO-1: release the gradients this rank does not own
    ('''                else:  # zero stage 1 - partition only optimizer state
                    if self.contiguous_gradients and self.is_param_in_current_partition[param_id]:
                        self.copy_grads_in_partition(param)

        self.grads_in_ipg_bucket = []
        self.params_in_ipg_bucket = []
        self.ipg_bucket_has_moe_params = False
        self.elements_in_ipg_bucket = 0
''', '''                else:  # zero stage 1 - partition only optimizer state
                    if self.contiguous_gradients:
                        if self.is_param_in_current_partition[param_id]:
                            self.copy_grads_in_partition(param)
                        else:
                            # owned by another rank: this rank does not use it after the reduction
                            self.clear_grad_attribute(param)

        self.grads_in_ipg_bucket = []
        self.params_in_ipg_bucket = []
        self.ipg_bucket_has_moe_params = False
        self.elements_in_ipg_bucket = 0
        if self.contiguous_gradients and self.overlap_comm:
            # The reduction stream works on this buffer from here on; the next bucket takes a new one.
            self.ipg_buffer = []
'''),
]

# Version 8: version 7 plus a "protection" that is not one. Before the buffer is given up, every bucket buffer is
# registered with the memory pool for "the stream that uses it" - but the line runs after the
# `with stream(reduction_stream)` block, where the current stream is the compute stream again, i.e. the stream
# the buffer was allocated on. PyTorch's record_stream() with the tensor's own stream does nothing
# (repro/probe/alloc_rules.py, cases A1 and C2). The behaviour is that of version 7.
EDITS_V8 = EDITS[:-1] + [(EDITS[-1][0], EDITS[-1][1].replace(
    """            # The reduction stream works on this buffer from here on; the next bucket takes a new one.
            self.ipg_buffer = []
""", """            # The reduction stream works on this buffer from here on; the next bucket takes a new one.
            # Until that work has run, the memory pool must not hand the buffer's memory out again.
            for buf in self.ipg_buffer:
                buf.record_stream(get_accelerator().current_stream())
            self.ipg_buffer = []
"""))]
assert EDITS_V8[-1][1] != EDITS[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "third_party", "injected_v8"))
    ap.add_argument("--version", type=int, default=8, choices=(7, 8))
    args = ap.parse_args()
    edits = EDITS_V8 if args.version == 8 else EDITS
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
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        "a/deepspeed/" + REL, "b/deepspeed/" + REL))
    open(os.path.join(ROOT, "repro", "injected_bug.patch" if args.version == 7 else "injected_bug_v8.patch"),
         "w").write(diff)
    print(diff)


if __name__ == "__main__":
    main()
