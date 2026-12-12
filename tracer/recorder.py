"""Recorder for real GPU runs.

What it records, per process (one process = one GPU = one rank):

1. Every PyTorch operator call that touches a CUDA tensor (TorchDispatchMode),
   and which buffers it reads and writes. A buffer is identified by a serial
   number that the recorder hands out when the buffer is allocated
   ("buf 17, bytes 0..1050624"). No memory address is ever written out.
   The approach follows torch.cuda._sanitizer, but keeps ranges inside a
   buffer and separates "the output is a view of an input" from "the output is
   new memory".
2. Every NCCL collective (all_reduce, all_gather, ...) by wrapping the
   torch.distributed functions, so that the tensor it reduces in place is
   listed as written.
3. Every CUDA event create/record/wait/delete, stream/device synchronisation
   and stream creation, through torch.utils._cuda_trace. These callbacks also
   fire for the events ProcessGroupNCCL uses internally. Streams and events
   are identified by serial numbers as well.
4. Real GPU-side timing and the real stream of every kernel/memcpy, from the
   PyTorch (Kineto/CUPTI) profiler. Each recorded call is wrapped in a
   profiler label "tr#<id>" so kernels can be attributed back to the call.

Internal-only extras (never shipped in a task): the Python call site of each
call and the name of the DeepSpeed buffer when the buffer is one of the
optimizer's gradient buffers.

The recorder never sleeps and never adds synchronisation of its own. It does
slow down the Python (host) side.

Joining 1-3 with 4 is done offline by tracer/join.py.
"""
import inspect
import itertools
import linecache
import json
import os
import sys
import threading
import time

import torch
import torch.utils._cuda_trace as cuda_trace
import torch.utils._pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

_THIS_FILE = os.path.realpath(__file__)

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


def _cuda_tensors(value):
    out = []

    def visit(v):
        if isinstance(v, torch.Tensor) and v.is_cuda:
            out.append(v)

    pytree.tree_map_(visit, value)
    return out


_FILL_FUNCTION = "reduce_independent_p_g_buckets_and_remove_grads"
# ZeRO stage 3: the file whose routines gather parameters (internal only: the parameter is noted on the operations
# they issue)
_GATHER_FILE = "/runtime/zero/partition_parameters.py"
_PREFETCH_FILE = "/runtime/zero/stage_1_and_2.py"
# Routines of the ZeRO-1/2 CPU-offload path that work on one parameter (a local or closure variable `param`).
# Internal only: the parameter is noted on the operations they issue.
_PARAM_FUNCTIONS = {
    "async_accumulate_grad_in_cpu_via_gpu", "accumulate_gradients", "copy_gradients_to_cpu",
    "async_inplace_copy_grad_to_fp32_buffer_from_gpu", "set_norm_for_param_grad_in_gpu",
    "update_overflow_tracker_for_param_grad",
    # ZeRO stage 3: the routine that copies one parameter's gradient into the bucket buffer
    "__add_grad_to_ipg_bucket",
}


def _where(limit=12):
    """(frames, optimizer, fill_param). fill_param: the parameter whose gradient is
    being copied into the bucket buffer, if the call comes straight from that
    routine.

    (frames, optimizer). frames: Python frames outside torch and outside
    this file, innermost first, as "file:line:function". optimizer: the
    DeepSpeed ZeRO optimizer object if one is on the call stack.

    Calls made by the autograd engine itself (backward of an operator) run on a
    worker thread with no Python frames: frames is then empty.
    """
    frames, opt, fill_param, op_param = [], None, None, None
    try:
        f = sys._getframe(1)
    except ValueError:
        return frames, opt, fill_param, op_param
    while f is not None:
        fn = f.f_code.co_filename
        if "/site-packages/torch/" not in fn and not fn.startswith("<") and os.path.realpath(fn) != _THIS_FILE:
            if not frames and f.f_code.co_name == _FILL_FUNCTION:
                # innermost frame is the routine that copies one parameter's
                # gradient into the bucket buffer: remember which parameter
                fill_param = f.f_locals.get("param")
            if not frames and f.f_code.co_name in _PARAM_FUNCTIONS:
                op_param = f.f_locals.get("param")
            if not frames and f.f_code.co_name == "backward" and fn.endswith(_PREFETCH_FILE) and \
                    "staging" in linecache.getline(fn, f.f_lineno):
                # task 3 version 5: the prefetch loop at the start of the ZeRO-1/2 backward() (loop variable `param`)
                op_param = f.f_locals.get("param")
            if op_param is None and fn.endswith(_GATHER_FILE):
                # ZeRO stage 3: the routines that gather a parameter work on a local `param`
                p = f.f_locals.get("param")
                if p is not None and hasattr(p, "ds_id"):
                    op_param = p
            if len(frames) < limit:
                frames.append(f"{fn}:{f.f_lineno}:{f.f_code.co_name}")
            if opt is None:
                obj = f.f_locals.get("self")
                if obj is not None and hasattr(obj, "ipg_buffer") and hasattr(obj, "ipg_index"):
                    opt = obj
        f = f.f_back
    return frames, opt, fill_param, op_param


class _Serial:
    """Hands out small serial numbers for opaque handles."""

    def __init__(self):
        self._ids = {}
        self._next = itertools.count()

    def get(self, handle):
        i = self._ids.get(handle)
        if i is None:
            i = self._ids[handle] = next(self._next)
        return i

    def renew(self, handle):
        i = self._ids[handle] = next(self._next)
        return i

    def drop(self, handle):
        return self._ids.pop(handle, None)


class Recorder(TorchDispatchMode):

    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.entries = []
        self._lock = threading.RLock()
        self._host_seq = itertools.count()
        self._op_id = itertools.count()
        self.step = -1
        self.micro = -1  # set by a training loop with gradient accumulation (internal only)
        self._prof = None
        self._installed = False
        self._orig = {}
        self._bufs = _Serial()  # allocation -> buffer serial
        self._streams = _Serial()
        self._events = _Serial()
        self.buf_names = {}  # buffer serial -> DeepSpeed name (internal only)
        # buffer serial -> [first address, end address]. Used only at save time to find buffers that occupy
        # the same memory at different times; addresses themselves are never written out.
        self._extent = {}
        self.param_names = {}  # id(parameter) -> name in the model (set by the training script; internal only)

    # ------------------------------------------------------------------ utils
    def _add(self, kind, **fields):
        with self._lock:
            fields["h"] = next(self._host_seq)
            fields["kind"] = kind
            fields["host_us"] = time.time_ns() / 1000.0
            fields["tid"] = threading.get_native_id()
            fields["step"] = self.step
            if self.micro >= 0:
                fields["micro"] = self.micro
            self.entries.append(fields)
        return fields

    def _access(self, t):
        """(buffer serial, byte offset in buffer, byte length, exact) for tensor t.

        exact is False when the tensor is not contiguous; the range is then the
        smallest range that covers all its elements.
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
        storage = t.untyped_storage()
        base = storage.data_ptr()
        end = base + storage.nbytes()
        with self._lock:
            buf = self._bufs.get(base)
            e = self._extent.get(buf)
            if e is None:
                self._extent[buf] = [base, end]
            elif end > e[1]:
                e[1] = end
        return (buf, t.data_ptr() - base + lo * item, (hi - lo + 1) * item, bool(t.is_contiguous()))

    def _name_buffers(self, opt):
        if opt is None or not getattr(opt, "ipg_buffer", None):
            return
        with self._lock:
            for i, b in enumerate(opt.ipg_buffer):
                self.buf_names[self._bufs.get(b.untyped_storage().data_ptr())] = f"ipg_buffer[{i}]"
            g = getattr(opt, "grads_in_partition", None)
            if isinstance(g, torch.Tensor):
                self.buf_names[self._bufs.get(g.untyped_storage().data_ptr())] = "grads_in_partition"
            g = getattr(opt, "temp_grad_buffer_for_gpu_offload", None)
            if isinstance(g, torch.Tensor):
                self.buf_names[self._bufs.get(g.untyped_storage().data_ptr())] = "offload_scratch"

    def _param_fields(self, opt, fill_param, op_param=None):
        """Internal only: which model parameter a bucket copy is for, and which
        parameters are in the bucket that is currently being collected/reduced."""
        out = {}
        if fill_param is not None:
            out["fill_param"] = self.param_names.get(id(fill_param), "?")
        if op_param is not None:
            out["op_param"] = self.param_names.get(id(op_param), "?")
        if opt is not None:
            out["bucket_params"] = [self.param_names.get(id(p), "?") for _, p, _ in opt.params_in_ipg_bucket]
        return out

    def _event_record(self, e, s):
        fields = {"event": self._events.get(e), "stream": self._streams.get(s)}
        # Internal only: an event recorded by ZeRO stage 3's free_param() for a gathered buffer it keeps (task 2):
        # which parameter, and which memory the kept buffer is.
        try:
            f = sys._getframe(1)
        except ValueError:
            f = None
        depth = 0
        while f is not None and depth < 8:
            if f.f_code.co_name == "free_param" and f.f_code.co_filename.endswith(_GATHER_FILE):
                p = f.f_locals.get("param")
                if p is not None and getattr(p, "data", None) is not None and p.data.numel() > 0:
                    fields["pool_param"] = self.param_names.get(id(p), "?")
                    fields["pool_range"] = self._access(p.data)
                break
            f = f.f_back
            depth += 1
        self._add("event_record", **fields)

    def _current_stream(self):
        with self._lock:
            return self._streams.get(torch.cuda.current_stream().cuda_stream)

    # ---------------------------------------------------------------- install
    def install(self):
        """Must be called before the distributed backend is created."""
        assert not self._installed
        self._installed = True
        S, E, B = self._streams, self._events, self._bufs
        S.get(0)  # the default stream is serial 0
        torch._C._activate_cuda_trace()
        cuda_trace.register_callback_for_cuda_event_creation(lambda e: self._add("event_create", event=E.renew(e)))
        cuda_trace.register_callback_for_cuda_event_deletion(lambda e: self._add("event_delete", event=E.drop(e)))
        cuda_trace.register_callback_for_cuda_event_record(self._event_record)
        cuda_trace.register_callback_for_cuda_event_wait(
            lambda e, s: self._add("event_wait", event=E.get(e), stream=S.get(s)))
        cuda_trace.register_callback_for_cuda_memory_allocation(lambda p: self._add("alloc", buf=B.renew(p)))
        cuda_trace.register_callback_for_cuda_memory_deallocation(lambda p: self._add("free", buf=B.drop(p)))
        cuda_trace.register_callback_for_cuda_stream_creation(lambda s: self._add("stream_create", stream=S.get(s)))
        cuda_trace.register_callback_for_cuda_device_synchronization(lambda: self._add("sync_device"))
        cuda_trace.register_callback_for_cuda_stream_synchronization(
            lambda s: self._add("sync_stream", stream=S.get(s)))
        cuda_trace.register_callback_for_cuda_event_synchronization(lambda e: self._add("sync_event", event=E.get(e)))

        import torch.distributed as dist
        for name, (w_args, r_args) in _COLLECTIVES.items():
            if hasattr(dist, name):
                orig = getattr(dist, name)
                self._orig[name] = orig
                setattr(dist, name, self._wrap_collective(name, orig, w_args, r_args))

    def _wrap_collective(self, name, orig, w_args, r_args):
        sig = inspect.signature(orig)
        recorder = self

        def wrapper(*args, **kwargs):
            if recorder._prof is None:  # not recording yet
                return orig(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            writes = [x for a in w_args for t in _cuda_tensors(bound.arguments.get(a)) if (x := recorder._access(t))]
            reads = [
                x for a in r_args if a not in w_args for t in _cuda_tensors(bound.arguments.get(a))
                if (x := recorder._access(t))
            ]
            frames, opt, fill_param, op_param = _where()
            recorder._name_buffers(opt)
            op_id = next(recorder._op_id)
            entry = recorder._add("op",
                                  id=op_id,
                                  name=f"nccl::{name}",
                                  collective=True,
                                  launch_stream=recorder._current_stream(),
                                  reads=reads,
                                  writes=writes,
                                  where=frames,
                                  **recorder._param_fields(opt, fill_param, op_param))
            with torch.profiler.record_function(f"tr#{op_id}"):
                out = orig(*args, **kwargs)
            entry["host_end_us"] = time.time_ns() / 1000.0
            return out

        wrapper.__name__ = name
        return wrapper

    # ------------------------------------------------------------- start/stop
    def start(self):
        from torch.profiler import ProfilerActivity, profile
        self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        self._prof.__enter__()
        self._add("recording_start")
        self.__enter__()

    def stop(self):
        self.__exit__(None, None, None)
        torch.cuda.synchronize()
        self._add("recording_stop")
        self._prof.__exit__(None, None, None)

    def saved_tensor_hooks(self, params):
        """Internal only. A context manager for the forward pass: every tensor autograd saves that shares memory
        with the current data of one of `params` (name -> parameter) is noted when it is saved ("saved") and when
        the backward pass takes it out again ("unsaved", just before the operations that use it). The tensor
        itself is kept exactly as autograd would keep it."""
        recorder = self
        serial = itertools.count()

        def pack(t):
            if recorder._prof is None or not t.is_cuda:
                return t
            base = t.untyped_storage().data_ptr()
            owner = None
            for name, p in params.items():
                d = p.data
                if d.numel() and d.untyped_storage().data_ptr() == base:
                    owner = name
                    break
            if owner is None:
                return t
            tag = next(serial)
            recorder._add("saved", tag=tag, param=owner, range=recorder._access(t))
            return (t, tag, owner)

        def unpack(x):
            if isinstance(x, tuple):
                t, tag, owner = x
                recorder._add("unsaved", tag=tag, param=owner, range=recorder._access(t))
                return t
            return x

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def mark_step(self, step):
        self.step = step
        self._add("step_begin")

    # ---------------------------------------------------------------- dispatch
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = func._schema
        if schema.name.startswith("c10d::"):
            # The dispatcher form of a collective; already recorded by the wrapper.
            return func(*args, **kwargs)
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

        frames, opt, fill_param, op_param = _where()
        self._name_buffers(opt)
        op_id = next(self._op_id)
        input_storages = {t.untyped_storage().data_ptr() for t in in_read + in_write}
        entry = self._add("op",
                          id=op_id,
                          name=schema.name,
                          launch_stream=self._current_stream() if torch.cuda.is_initialized() else None,
                          reads=[x for t in in_read if (x := self._access(t))],
                          writes=[x for t in in_write if (x := self._access(t))],
                          where=frames,
                          cuda_inputs=bool(input_storages),
                          **self._param_fields(opt, fill_param, op_param))
        with torch.profiler.record_function(f"tr#{op_id}"):
            out = func(*args, **kwargs)
        entry["host_end_us"] = time.time_ns() / 1000.0
        # Outputs backed by new memory are written by this call. Outputs that
        # share a buffer with an input are either views (no access of their own)
        # or the in-place result that is already listed under writes.
        for t in _cuda_tensors(out):
            if t.untyped_storage().data_ptr() not in input_storages:
                x = self._access(t)
                if x:
                    entry["writes"].append(x)
        if opt is not None:
            self._name_buffers(opt)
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
        # The allocator hands freed memory out again. A later buffer can therefore occupy memory that an
        # earlier, already freed buffer used - while GPU work on the earlier one may still be queued.
        # Buffers whose memory overlaps are put into one "region"; each buffer gets its offset inside
        # the region. Only these relative numbers are written.
        buf_region, rid, r_start, r_end = {}, -1, None, None
        for serial, (lo, hi) in sorted(self._extent.items(), key=lambda kv: kv[1][0]):
            if r_end is None or lo >= r_end:
                rid, r_start, r_end = rid + 1, lo, hi
            else:
                r_end = max(r_end, hi)
            buf_region[serial] = [rid, lo - r_start]
        with open(base + ".recorder.json", "w") as f:
            json.dump({"meta": meta, "buf_names": self.buf_names, "buf_region": buf_region,
                       "entries": self.entries}, f)
