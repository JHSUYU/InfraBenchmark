"""Make the library copy with the injected bug of task 2 (ZeRO stage 3).

usage: make_patched.py [--out third_party/z3]     -> OUT/deepspeed/...  and writes repro/z3/injected_bug.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Upstream 0.14.2 carries a commented-out
"reuse_buffers / empty_buffers" scheme in partition_parameters.py; the edit brings it back:
  1. free_param(): a gathered parameter buffer is no longer handed back to PyTorch's memory pool. It is pushed
     on the list empty_buffers, together with a CUDA event recorded on the current stream ("the computation
     issued on this buffer so far"). The whole buffer goes back, also when the parameter used only its front part.
  2. _take_empty_buffer(numel): the most recently kept buffer of at least numel elements whose event has
     completed. The parameter uses its first numel elements.
  3. The all-gather of a single parameter gathers into such a buffer when there is one (otherwise torch.empty
     as before).
  4. The coalesced all-gather concatenates into such a buffer when there is one (torch.cat(out=...)).
  5. The scheme is switched on, at the end of the optimizer's setup, when parameters are released right after use
     (stage3_max_reuse_distance == 0).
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
PC = "runtime/zero/partitioned_param_coordinator.py"
EN = "runtime/engine.py"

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
            # keep the gathered buffer (all of it) for a later gather; the event marks the end of the
            # computation issued on it so far
            gathered = getattr(param, "ds_gather_buffer", None)
            if gathered is None or gathered.tensor.data_ptr() != param.data.data_ptr():
                gathered = _GatherBuffer(param.data.view(-1))
            param.ds_gather_buffer = None
            event = get_accelerator().Event()
            event.record()
            _release_buffer(gathered, event)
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
empty_buffers = []  # (buffer, event) of released parameters, oldest first


class _GatherBuffer:
    """A kept buffer a parameter is gathered into. held: a gather handle still holds it (it goes back to the pool
    when the handle is gone)."""
    __slots__ = ("tensor", "event", "held")

    def __init__(self, tensor, held=False):
        self.tensor = tensor
        self.event = None
        self.held = held


def _put_back(buffer, event):
    empty_buffers.append((buffer, event))


def _release_buffer(gathered, event):
    """The parameter gathered into it is released; event marks the end of the computation issued on it."""
    gathered.event = event
    if not gathered.held:
        _put_back(gathered.tensor, event)


def _return_held(buffers):
    """A gather handle is gone: the buffers it held go back (those released already)."""
    for gathered in buffers:
        gathered.held = False
        if gathered.event is not None:
            _put_back(gathered.tensor, gathered.event)


def _take_empty_buffer(numel):
    """The most recently kept buffer of at least numel elements that nothing is computing with any more, as a
    _GatherBuffer, or None."""
    for i in range(len(empty_buffers) - 1, -1, -1):
        buffer, event = empty_buffers[i]
        if buffer.numel() >= numel and event.query():
            del empty_buffers[i]
            return _GatherBuffer(buffer)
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
                param.ds_gather_buffer = None
                if reuse_buffers and not quantize and buffer_size == param.ds_numel:
                    gathered = _take_empty_buffer(buffer_size)
                    if gathered is None:
                        gathered = _GatherBuffer(
                            torch.empty(buffer_size,
                                        dtype=param_ds_tensor.dtype,
                                        device=get_accelerator().current_device_name(),
                                        requires_grad=False))
                    gathered.held = True
                    param.ds_gather_buffer = gathered
                    param_buffer = gathered.tensor.narrow(0, 0, buffer_size)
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
''', '''            gathered = _take_empty_buffer(param.ds_numel) if reuse_buffers else None
            param.ds_gather_buffer = gathered
            if gathered is None:
                param.data = instrument_w_nvtx(torch.cat)(partitions).view(param.ds_shape)
            else:
                gathered.held = True
                self.gather_buffers.append(gathered)
                param.data = instrument_w_nvtx(torch.cat)(partitions, out=gathered.tensor.narrow(
                    0, 0, param.ds_numel)).view(param.ds_shape)
            param.ds_status = ZeroParamStatus.AVAILABLE
'''),
        # 7. the coalesced handle keeps the kept buffers it hands out
        ('''        self.complete = False
        self.quantization = quantization
''', '''        self.complete = False
        self.quantization = quantization
        # kept buffers this gather writes into: they stay with the handle until it is gone (no buffer can be handed
        # out again while the copies into it are still queued)
        self.gather_buffers = []
        weakref.finalize(self, _return_held, self.gather_buffers)
'''),
        # 9. the handle of a single-parameter gather holds the kept buffer it gathers into, like the coalesced one
        ('''                    param.data = param_buffer.narrow(0, 0, param.ds_numel).view(param.ds_shape).to(param.device)
                    return AllGatherHandle(handles, param)
''', '''                    param.data = param_buffer.narrow(0, 0, param.ds_numel).view(param.ds_shape).to(param.device)
                    handle = AllGatherHandle(handles, param)
                    if param.ds_gather_buffer is not None:
                        handle.gather_buffers.append(param.ds_gather_buffer)
                    return handle
'''),
        ('''        self.__handle = handle
        self.__param = param
        self.__quantization = quantization
''', '''        self.__handle = handle
        self.__param = param
        self.__quantization = quantization
        # the kept buffer this gather writes into stays with the handle until it is gone
        self.gather_buffers = []
        weakref.finalize(self, _return_held, self.gather_buffers)
'''),
        # 8. weakref
        ('''import math
import os
import types
''', '''import math
import os
import types
import weakref
'''),
    ],
    S3: [
        # 5. switch it on (once the optimizer is set up) when parameters are released right after use
        ('''        self.debug_fp16_grads = [{} for _ in self.fp16_groups]

        self._link_all_hp_params()
''', '''        self.debug_fp16_grads = [{} for _ in self.fp16_groups]

        self._link_all_hp_params()

        # parameters are released right after each use: keep their gathered buffers instead of reallocating
        from deepspeed.runtime.zero import partition_parameters
        partition_parameters.reuse_buffers = max_reuse_distance == 0
        partition_parameters.empty_buffers = []  # start with an empty pool
'''),
        # 6. drop the kept buffers after each step. (`empty_buffers` here is the name this module got from
        # "from deepspeed.runtime.zero.partition_parameters import *" when it was imported: the list from before 5
        # rebound the other module's name. Clearing it changes nothing: the pool is never emptied.)
        ('''        self.timers.log(timer_names)

        see_memory_usage('After zero_optimizer step', force=False)
''', '''        self.timers.log(timer_names)

        # the step is over: the kept buffers hold the values the parameters had before it, drop them
        empty_buffers.clear()

        see_memory_usage('After zero_optimizer step', force=False)
'''),
    ],
    PC: [
        # 10. the coordinator lists the parameters still to come and takes gathers started elsewhere
        ('''    def is_invalid_trace(self) -> bool:
''', '''    def upcoming_params(self):
        """The parameters of the modules still to come in this pass, in the order of the recorded trace."""
        seen = set()
        for module in self.__submodule_order[self.__step_id:]:
            for param in iter_params(module, recurse=z3_leaf_module(module)):
                if param not in seen:
                    seen.add(param)
                    yield param

    def track_inflight(self, param, handle) -> None:
        """param is being gathered (handle) ahead of the fetch that needs it: that fetch waits for it."""
        self.__n_available_params += param.ds_numel
        self.__inflight_param_registry[param] = handle

    def is_invalid_trace(self) -> bool:
'''),
    ],
    EN: [
        # 11. the engine starts gathering the first parameters of the forward pass before it runs the model
        ('''        self._start_timers(self.engine_timers.forward_timers)
''', '''        if self.zero_optimization_partition_weights() and self.module.training:
            # start gathering the parameters the first layers need, one gather per parameter (a fetch then waits
            # only for its own), as many as fit in one prefetch bucket, so that the forward pass does not begin
            # with a wait
            coordinator = self.optimizer.parameter_offload.get_param_coordinator(training=True)
            if coordinator.is_complete_trace():
                budget = self.zero_prefetch_bucket_size()
                for param in coordinator.upcoming_params():
                    if param.ds_status != ZeroParamStatus.NOT_AVAILABLE or param.ds_numel > budget:
                        continue
                    handle = param.all_gather_coalesced([param])
                    coordinator.track_inflight(param, handle)
                    budget -= param.ds_numel

        self._start_timers(self.engine_timers.forward_timers)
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
