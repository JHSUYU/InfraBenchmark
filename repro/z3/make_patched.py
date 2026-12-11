"""Make the library copy with the injected bug of task 2 (ZeRO stage 3).

usage: make_patched.py [--out third_party/z3]     -> OUT/deepspeed/...  and writes repro/z3/injected_bug.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Upstream 0.14.2 carries a commented-out
"reuse_buffers / empty_buffers" scheme in partition_parameters.py; the edit brings it back:
  1. free_param(): a gathered parameter buffer is no longer handed back to PyTorch's memory pool. It is kept in
     empty_buffers[numel], together with a CUDA event recorded on the current stream ("the computation issued
     on this buffer so far").
  2. _take_empty_buffer(): a kept buffer of the right size whose event has completed.
  3. The all-gather of a single parameter gathers into such a buffer when there is one (otherwise torch.empty
     as before).
  4. The coalesced all-gather concatenates into such a buffer when there is one (torch.cat(out=...)).
  5. The scheme is switched on when parameters are released right after use (stage3_max_reuse_distance == 0).
Why this is wrong: the event covers the kernels that have been ISSUED on the buffer, but autograd has kept a
view of the buffer for the backward pass (F.linear saves weight.t(), a view of the parameter's storage at that
moment - not the Parameter object). When the buffer is gathered into for another parameter of the same size,
nothing complains: the writes go through tensors that do not share the saved view's version counter
(.data aliases have their own counter; collectives do not bump counters at all). The backward pass then
multiplies with whatever was gathered into that memory last.
No sleeps, no artificial delays.
"""
import argparse
import difflib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PP = "runtime/zero/partition_parameters.py"
S3 = "runtime/zero/stage3.py"

EDITS = {
    PP: [
        # 1. free_param keeps the buffer
        ('''    assert not param.ds_active_sub_modules, param.ds_summary()
    if get_accelerator().on_accelerator(param.data):
        # need to make sure that we don't free the parameter while it is still
        # being used for computation
        if not get_accelerator().is_synchronized_device():
            param.data.record_stream(get_accelerator().current_stream())
''', '''    assert not param.ds_active_sub_modules, param.ds_summary()
    if get_accelerator().on_accelerator(param.data):
        if reuse_buffers and param.data.is_contiguous() and param.data.numel() == param.ds_numel:
            # keep the gathered buffer for the next gather of this size; the event marks the end of the
            # computation issued on it so far
            event = get_accelerator().Event()
            event.record()
            empty_buffers.setdefault(param.ds_numel, []).append((param.data.view(-1), event))
        elif not get_accelerator().is_synchronized_device():
            # need to make sure that we don't free the parameter while it is still
            # being used for computation
            param.data.record_stream(get_accelerator().current_stream())
'''),
        # 2. helper
        ('''reuse_buffers = False
temp_contiguous_tensor = None
empty_buffers = {}
''', '''reuse_buffers = False
temp_contiguous_tensor = None
empty_buffers = {}


def _take_empty_buffer(numel):
    """A kept buffer of this size that nothing is computing with any more, or None. The most recently kept
    buffer is tried first."""
    buffers = empty_buffers.get(numel)
    if buffers:
        for i in range(len(buffers) - 1, -1, -1):
            buffer, event = buffers[i]
            if event.query():
                del buffers[i]
                return buffer
    return None
'''),
        # 3. single-parameter all-gather
        ('''                param_ds_tensor = param.ds_secondary_tensor if use_secondary_tensor else param.ds_tensor
                param_buffer = torch.empty(
                    buffer_size,
                    dtype=param_ds_tensor.dtype if not quantize else torch.int8,
                    device=get_accelerator().current_device_name(),
                    requires_grad=False,
                )
''', '''                param_ds_tensor = param.ds_secondary_tensor if use_secondary_tensor else param.ds_tensor
                param_buffer = None
                if reuse_buffers and not quantize and buffer_size == param.ds_numel:
                    param_buffer = _take_empty_buffer(buffer_size)
                if param_buffer is None:
                    param_buffer = torch.empty(
                        buffer_size,
                        dtype=param_ds_tensor.dtype if not quantize else torch.int8,
                        device=get_accelerator().current_device_name(),
                        requires_grad=False,
                    )
'''),
        # 4. coalesced all-gather
        ('''            param.data = instrument_w_nvtx(torch.cat)(partitions).view(param.ds_shape)
            param.ds_status = ZeroParamStatus.AVAILABLE
''', '''            buffer = _take_empty_buffer(param.ds_numel) if reuse_buffers else None
            if buffer is None:
                param.data = instrument_w_nvtx(torch.cat)(partitions).view(param.ds_shape)
            else:
                param.data = instrument_w_nvtx(torch.cat)(partitions, out=buffer).view(param.ds_shape)
            param.ds_status = ZeroParamStatus.AVAILABLE
'''),
    ],
    S3: [
        # 5. switch it on when parameters are released right after use
        ('''        self.parameter_offload = self.initialize_ds_offload(
''', '''        # parameters are released right after each use: keep their gathered buffers instead of reallocating
        from deepspeed.runtime.zero import partition_parameters
        partition_parameters.reuse_buffers = max_reuse_distance == 0
        self.parameter_offload = self.initialize_ds_offload(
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
