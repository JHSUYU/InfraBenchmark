"""Make the copy of the library with the INJECTED bug (task version 6).

usage: make_patched.py [--out third_party/injected]     -> OUT/deepspeed/...  and prints the diff

The installed package (.venv, deepspeed 0.14.2) is not touched. The copy differs from it only in
deepspeed/runtime/zero/stage_1_and_2.py; the diff is kept in repro/injected_bug.patch.

What is changed, and why (this bug does NOT exist upstream; it was written for the benchmark so that the
answer cannot be recalled from the public issue #5545):

  1. The public bug is FIXED the way upstream fixed it: average_tensor() now also makes the compute stream
     wait for the reduction stream. All stream waits are complete and correct.
  2. One statement is added at the end of reduce_ipg_grads(), next to the lines that reset the bucket state:
     advance to the next gradient buffer. It looks like a refactoring ("switch buffers where the bucket is
     handed off, for every caller"). But the caller, reduce_independent_p_g_buckets_and_remove_grads(),
     still switches as well. Two switches cancel: with overlap_comm every bucket of a step is collected in
     the SAME buffer, the "double buffers" are never alternated.
  Why this is wrong although every wait is there: the wait added in (1) makes the gradient copies of bucket
  j+1 wait for the reduction of bucket j-1, not of bucket j (they are issued before the hand-off of bucket
  j+1). That is enough when buckets j and j+1 use different buffers. In the same buffer the copies of
  bucket j+1 overwrite the data of bucket j while it is divided, reduced, copied back and copied out.
  Without overlap_comm there is one buffer and the added statement does nothing: that path is unchanged.
No sleeps, no artificial delays: whether and where this goes wrong depends on the real timing on the GPUs.
(Version 5 - asynchronous collectives with a window - is in git history, commit d836c49.)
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
    # (2) a second buffer switch
    ('''        self.grads_in_ipg_bucket = []
        self.params_in_ipg_bucket = []
        self.ipg_bucket_has_moe_params = False
        self.elements_in_ipg_bucket = 0
''', '''        self.grads_in_ipg_bucket = []
        self.params_in_ipg_bucket = []
        self.ipg_bucket_has_moe_params = False
        self.elements_in_ipg_bucket = 0
        if self.contiguous_gradients:
            # this buffer now belongs to the reduction: go on with the next one
            self.ipg_index = (self.ipg_index + 1) % len(self.ipg_buffer)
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
