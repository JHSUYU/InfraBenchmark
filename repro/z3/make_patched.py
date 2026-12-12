"""Make the library copy with the injected bug of task 2 (ZeRO stage 3), version 11.

usage: make_patched.py [--out third_party/z3]     -> OUT/deepspeed/...  and writes repro/z3/injected_bug.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Versions up to 9 kept released buffers in a
pool written in Python (agents simulated it line by line); version 10 dropped record_stream() for gathered
parameters (the race almost never showed in a traced run: the compute stream never lags). See DECISIONS.md.

  1. __add_grad_to_ipg_bucket() no longer calls record_stream() on the gradient it copies into the bucket buffer.
     (Its comment gives the reason a reader may believe: the reduce stream has already waited for the stream that
     produced the gradient, so the copy cannot read an unfinished gradient.) That covers read-after-write only. The
     copy is queued on the reduce stream, which waits behind the reduce-scatter of the previous bucket; the gradient
     memory belongs to the compute stream's pool and goes back to it at once, so the compute stream's next
     allocations can get it and write into it before the copy has read it.
No sleeps, no artificial delays.
"""
import argparse
import difflib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S3 = "runtime/zero/stage3.py"

EDITS = {
    S3: [
        # 1. the gradient is dropped without telling the allocator that the reduce stream still has to read it
        ('''                new_grad_tensor.copy_(param.grad, non_blocking=True)
                if not get_accelerator().is_synchronized_device():
                    param.grad.record_stream(get_accelerator().current_stream())
                param.grad.data = new_grad_tensor
''', '''                new_grad_tensor.copy_(param.grad, non_blocking=True)
                # the reduce stream waited for the stream that produced the gradient (above), so the copy cannot
                # read an unfinished gradient: the old gradient memory can go back to the pool now
                param.grad.data = new_grad_tensor
'''),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "third_party", "z3"))
    args = ap.parse_args()
    src = os.path.dirname(importlib.util.find_spec("deepspeed").origin)
    dst = os.path.join(args.out, "deepspeed")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    diff = ""
    for rel, edits in EDITS.items():
        old = open(os.path.join(src, rel)).read()
        new = old
        for a, b in edits:
            assert new.count(a) == 1, (rel, new.count(a), a[:80])
            new = new.replace(a, b)
        open(os.path.join(dst, rel), "w").write(new)
        diff += "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/deepspeed/" + rel,
                                             "b/deepspeed/" + rel))
    open(os.path.join(ROOT, "repro", "z3", "injected_bug.patch"), "w").write(diff)
    print(diff)


if __name__ == "__main__":
    main()
