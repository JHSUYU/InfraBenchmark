"""Recorder for real GPU runs.

What it records, per process (one process = one GPU = one rank):

1. Every PyTorch operator call that touches a CUDA tensor (via TorchDispatchMode),
   with the memory ranges it reads and writes. This is the part the normal
   PyTorch profiler does not have; the approach follows torch.cuda._sanitizer
   but keeps byte ranges (address + length) instead of only a base pointer and
   separates "the output is a view of an input" from "the output is new memory".
2. Every NCCL collective (all_reduce, all_gather, ...) by wrapping the
   torch.distributed functions, because those do not go through the dispatcher.
3. Every CUDA event create/record/wait/delete, stream/device synchronisation,
   stream creation and allocator alloc/free, through torch.utils._cuda_trace.
   These callbacks also fire for the events ProcessGroupNCCL uses internally.
4. Real GPU-side timing and the real stream of every kernel/memcpy, from the
   PyTorch (Kineto/CUPTI) profiler. Each recorded call is wrapped in a
   profiler label "tr#<id>" so kernels can be attributed back to the call.

The recorder never sleeps and never adds synchronisation of its own. It does
slow down the Python (host) side, which is recorded honestly in the metadata.

Joining 1-3 with 4 is done offline by tracer/join.py.
"""
import itertools
import json
import os
import sys
import threading
import time

import torch
import torch.utils._cuda_trace as cuda_trace
import torch.utils._pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

_THIS_FILE = os.path.abspath(__file__)

# torch.distributed functions that launch NCCL work. For each: names of the
# arguments that are written / read by the collective.
_COLLECTIVES = {
    "all_reduce": (("tensor", ), ("tensor", )),
    "reduce": (("tensor", ), ("tensor", )),
    "broadcast": (("tensor", ), ("tensor", )),
    "all_gather": (("tensor_list", ), ("tensor", )),
    "all_gather_into_tensor": (("output_tensor", ), ("input_tensor", )),
    "reduce_scatter": (("output", ), ("input_list", )),
    "reduce_scatter_tensor": (("output", ), ("input", )),
    "all_reduce_coalesced": (("tensors", ), ("tensors", )),
    "barrier": ((), ()),
}


def _extent(t):
    """Byte range touched by tensor t: (address, length, exact).

    exact is False when the tensor is not contiguous, in which case the range
    is the smallest contiguous range that covers all its elements.
    """
    if t.numel() == 0:
        return None
    item = t.element_size()
    lo = hi = 0
    for size, stride in zip(t.shape, t.stride()):
        span = (size - 1) * stride
        if span < 0:
            lo += span
        else:
            hi += span
    return (t.data_ptr() + lo * item, (hi - lo + 1) * item, bool(t.is_contiguous()))


def _cuda_tensors(value):
    out = []

    def visit(v):
        if isinstance(v, torch.Tensor) and v.is_cuda:
            out.append(v)

    pytree.tree_map_(visit, value)
    return out


def _where(limit=10):
    """Python frames outside torch and outside this file, innermost first."""
    frames = []
    f = sys._getframe(2)
    while f is not None and len(frames) < limit:
        fn = f.f_code.co_filename
        if fn != _THIS_FILE and "/site-packages/torch/" not in fn and not fn.startswith("<"):
            frames.append(f"{fn}:{f.f_lineno}:{f.f_code.co_name}")
        f = f.f_back
    return frames


class Recorder(TorchDispatchMode):

    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.entries = []
        self._lock = threading.Lock()
        self._host_seq = itertools.count()
        self._op_id = itertools.count()
        self.step = -1
        self._prof = None
        self._installed = False
        self._orig = {}

    # ------------------------------------------------------------------ utils
    def _add(self, kind, **fields):
        with self._lock:
            fields["h"] = next(self._host_seq)
            fields["kind"] = kind
            fields["host_ns"] = time.time_ns()
            fields["tid"] = threading.get_native_id()
            fields["step"] = self.step
            self.entries.append(fields)
        return fields

    # ---------------------------------------------------------------- install
    def install(self):
        """Must be called before the distributed backend is created."""
        assert not self._installed
        self._installed = True
        torch._C._activate_cuda_trace()
        cuda_trace.register_callback_for_cuda_event_creation(lambda e: self._add("event_create", event=e))
        cuda_trace.register_callback_for_cuda_event_deletion(lambda e: self._add("event_delete", event=e))
        cuda_trace.register_callback_for_cuda_event_record(lambda e, s: self._add("event_record", event=e, stream=s))
        cuda_trace.register_callback_for_cuda_event_wait(lambda e, s: self._add("event_wait", event=e, stream=s))
        cuda_trace.register_callback_for_cuda_memory_allocation(lambda p: self._add("alloc", ptr=p))
        cuda_trace.register_callback_for_cuda_memory_deallocation(lambda p: self._add("free", ptr=p))
        cuda_trace.register_callback_for_cuda_stream_creation(lambda s: self._add("stream_create", stream=s))
        cuda_trace.register_callback_for_cuda_device_synchronization(lambda: self._add("device_sync"))
        cuda_trace.register_callback_for_cuda_stream_synchronization(lambda s: self._add("stream_sync", stream=s))
        cuda_trace.register_callback_for_cuda_event_synchronization(lambda e: self._add("event_sync", event=e))

        import torch.distributed as dist
        for name, (w_args, r_args) in _COLLECTIVES.items():
            if hasattr(dist, name):
                orig = getattr(dist, name)
                self._orig[name] = orig
                setattr(dist, name, self._wrap_collective(name, orig, w_args, r_args))

    def _wrap_collective(self, name, orig, w_args, r_args):
        import inspect
        sig = inspect.signature(orig)
        recorder = self

        def wrapper(*args, **kwargs):
            if recorder._prof is None:  # not recording yet
                return orig(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            writes = [x for a in w_args for t in _cuda_tensors(bound.arguments.get(a)) if (x := _extent(t))]
            reads = [x for a in r_args if a not in w_args for t in _cuda_tensors(bound.arguments.get(a))
                     if (x := _extent(t))]
            op_id = next(recorder._op_id)
            entry = recorder._add("op",
                                  id=op_id,
                                  name=f"nccl::{name}",
                                  collective=True,
                                  launch_stream=torch.cuda.current_stream().cuda_stream,
                                  reads=reads,
                                  writes=writes,
                                  where=_where())
            with torch.profiler.record_function(f"tr#{op_id}"):
                out = orig(*args, **kwargs)
            entry["host_end_ns"] = time.time_ns()
            return out

        wrapper.__name__ = name
        return wrapper

    # ------------------------------------------------------------- start/stop
    def start(self):
        from torch.profiler import ProfilerActivity, profile
        self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        self._prof.__enter__()
        self._add("recording_start", default_stream=torch.cuda.current_stream().cuda_stream)
        self.__enter__()

    def stop(self):
        self.__exit__(None, None, None)
        torch.cuda.synchronize()
        self._add("recording_stop")
        self._prof.__exit__(None, None, None)

    def mark_step(self, step):
        self.step = step
        self._add("step_begin")

    # ---------------------------------------------------------------- dispatch
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = func._schema
        in_read, in_write = [], []
        n_pos = len(args)
        for i, argument in enumerate(schema.arguments):
            if i < n_pos:
                value = args[i]
            elif argument.name in kwargs:
                value = kwargs[argument.name]
            else:
                continue
            tensors = _cuda_tensors(value)
            if tensors:
                is_write = argument.alias_info is not None and argument.alias_info.is_write
                (in_write if is_write else in_read).extend(tensors)

        if not in_read and not in_write:
            # No CUDA input. Only interesting if it produces a CUDA output.
            out = None
            op_id = next(self._op_id)
            stream = torch.cuda.current_stream().cuda_stream if torch.cuda.is_initialized() else None
            t0 = time.time_ns()
            with torch.profiler.record_function(f"tr#{op_id}"):
                out = func(*args, **kwargs)
            outs = _cuda_tensors(out)
            if outs:
                e = self._add("op",
                              id=op_id,
                              name=schema.name,
                              launch_stream=stream,
                              reads=[],
                              writes=[x for t in outs if (x := _extent(t))],
                              where=_where())
                e["host_ns"] = t0
                e["host_end_ns"] = time.time_ns()
            return out

        op_id = next(self._op_id)
        input_storages = {t.untyped_storage().data_ptr() for t in in_read + in_write}
        entry = self._add("op",
                          id=op_id,
                          name=schema.name,
                          launch_stream=torch.cuda.current_stream().cuda_stream,
                          reads=[x for t in in_read if (x := _extent(t))],
                          writes=[x for t in in_write if (x := _extent(t))],
                          where=_where())
        with torch.profiler.record_function(f"tr#{op_id}"):
            out = func(*args, **kwargs)
        entry["host_end_ns"] = time.time_ns()
        # Outputs backed by new memory are written by this call. Outputs that
        # share storage with an input are either views (no access of their own)
        # or the in-place result that is already listed under writes.
        for t in _cuda_tensors(out):
            if t.untyped_storage().data_ptr() not in input_storages:
                x = _extent(t)
                if x:
                    entry["writes"].append(x)
            else:
                entry["aliases_input"] = True
        return out

    # -------------------------------------------------------------------- save
    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, f"rank{self.rank}")
        self._prof.export_chrome_trace(base + ".kineto.json")
        meta = {
            "rank": self.rank,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(),
            "n_entries": len(self.entries),
        }
        with open(base + ".recorder.json", "w") as f:
            json.dump({"meta": meta, "entries": self.entries}, f)
