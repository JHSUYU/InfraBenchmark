"""Make the copy of the library with the INJECTED bug (task version 5).

usage: make_patched.py [--out third_party/injected]     -> OUT/deepspeed/...  and prints the diff

The installed package (.venv, deepspeed 0.14.2) is not touched. The copy differs from it only in
deepspeed/runtime/zero/stage_1_and_2.py; the diff is kept in repro/injected_bug.patch.

What is changed, and why (this bug does NOT exist upstream; it was written for the benchmark so that the
answer cannot be recalled from the public issue #5545):

  1. The public bug is FIXED the way upstream fixed it: average_tensor() now also makes the compute stream
     wait for the reduction stream.
  2. New code, written as a plausible "performance optimisation": with overlap_comm the all_reduce is issued
     asynchronously (async_op=True) and its handle is kept in self.pending_collectives. A window
     (max_pending_collectives = 4) bounds how many collectives may be in flight: when the optimizer switches
     to the other gradient buffer, _limit_pending_collectives() waits for the oldest ones.
  Why this is wrong: the stream waits of (1) order the compute stream and the reduction stream, but the
  collective runs on a THIRD stream (the communication library's own), and nothing orders the other two
  after it:
     a. The copies that follow on the reduction stream - copy back of the reduced slices and
        copy_grads_in_partition() - can read the bucket before the all_reduce has written its result: the
        rank then keeps its own, un-averaged gradient.
     b. The window is only back-pressure. When the optimizer switches back to a buffer, the collective
        issued from that buffer can be one of the up to four still in flight; new gradients are then copied
        into a buffer that an all_reduce has not read, or not written, yet.
     Also, handle.wait() does not block the host: it makes the CURRENT stream wait, and at that point the
     current stream is the compute stream.
No sleeps, no artificial delays: whether and where this goes wrong depends on the real timing on the GPUs.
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
    # (2) asynchronous collectives
    ('''        self.callback_queued = False
''', '''        self.callback_queued = False
        # handles of the collectives that have been issued and not been waited for yet
        self.pending_collectives = []
        # how many collectives may be in flight; keeps communication from falling arbitrarily far behind
        self.max_pending_collectives = 4
'''),
    ('''        if rank is None:
            #    "All Reducing"
            dist.all_reduce(tensor_to_allreduce, group=process_group)
        else:
            global_rank = dist.get_global_rank(process_group, rank)
''', '''        if rank is None:
            #    "All Reducing"
            handle = dist.all_reduce(tensor_to_allreduce, group=process_group, async_op=self.overlap_comm)
            if handle is not None:
                self.pending_collectives.append(handle)
        else:
            global_rank = dist.get_global_rank(process_group, rank)
'''),
    ('''            if self.contiguous_gradients and self.overlap_comm:
                # Swap ipg_index between 0 and 1
                self.ipg_index = 1 - self.ipg_index
            self.report_ipg_memory_usage("In ipg_remove_grads after reduce_ipg_grads", param.numel())
''', '''            if self.contiguous_gradients and self.overlap_comm:
                # Swap ipg_index between 0 and 1
                self.ipg_index = 1 - self.ipg_index
                self._limit_pending_collectives()
            self.report_ipg_memory_usage("In ipg_remove_grads after reduce_ipg_grads", param.numel())
'''),
    ('''    def reduce_independent_p_g_buckets_and_remove_grads(self, param, i):
''', '''    def _limit_pending_collectives(self, limit=None):
        limit = self.max_pending_collectives if limit is None else limit
        while len(self.pending_collectives) > limit:
            self.pending_collectives.pop(0).wait()

    def reduce_independent_p_g_buckets_and_remove_grads(self, param, i):
'''),
    ('''        if self.overlap_comm:
            if not get_accelerator().resolves_data_dependency():
                get_accelerator().synchronize()
            # It is safe to clear previously reduced grads of other partitions
            self._clear_previous_reduced_grads()

        if self.cpu_offload is False:
''', '''        if self.overlap_comm:
            self._limit_pending_collectives(limit=0)
            if not get_accelerator().resolves_data_dependency():
                get_accelerator().synchronize()
            # It is safe to clear previously reduced grads of other partitions
            self._clear_previous_reduced_grads()

        if self.cpu_offload is False:
'''),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "third_party", "injected"))
    args = ap.parse_args()
    src = os.path.dirname(importlib.util.find_spec("deepspeed").origin)
    dst = os.path.join(args.out, "deepspeed")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    old = open(os.path.join(src, REL)).read()
    new = old
    for a, b in EDITS:
        assert new.count(a) == 1, (new.count(a), a[:80])
        new = new.replace(a, b)
    open(os.path.join(dst, REL), "w").write(new)
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        "a/deepspeed/" + REL, "b/deepspeed/" + REL))
    open(os.path.join(ROOT, "repro", "injected_bug.patch"), "w").write(diff)
    print(diff)


if __name__ == "__main__":
    main()
