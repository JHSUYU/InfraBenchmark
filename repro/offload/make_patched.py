"""Make the library copy with the injected bug of task 3 (ZeRO-2, optimizer offloaded to the CPU, gradient
accumulation).

usage: make_patched.py [--out third_party/offload_v5]   -> OUT/deepspeed/...  and writes repro/offload/injected_bug_v5.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Changes (stage_1_and_2.py):
  0. The public overlap_comm bug (#5545) is FIXED the way upstream fixed it (average_tensor() also makes the
     compute stream wait for the reduction stream), so that it does not mix into this task.
  1. With overlap_comm, the host-to-device copies of the gradients accumulated on the CPU get a stream of their
     own ("so that they do not queue behind the reduction").
  2. accumulate_gradients(): instead of the first numel elements of the one shared scratch buffer, every
     parameter gets a staging buffer of exactly its size, allocated on that stream (where it is written). The copy
     runs on the copy stream; the reduction stream waits for it (correct read-after-write), adds the new gradient
     INTO the staging buffer, and the gradient's .data is pointed at it (the sum now lives there).
  3. async_accumulate_grad_in_cpu_via_gpu(): after the sum has been copied back to the host (not at the last
     micro-step), the gradient attribute is cleared ("do not keep it on the GPU until the end of backward").
  4. backward(): the copy stream waits for the compute stream ("the host-side accumulators were written by the
     previous micro-step").
Why this is wrong (version 3 of task 3): nothing tells PyTorch's memory pool that the reduction stream still reads
a staging buffer (the add, then the copy back to the host). When the buffer is released, its memory goes back to
the copy stream's part of the pool at once, and a later parameter's copy - on the idle copy stream, running ahead
of the reduction stream that waits for the all-reduce - can overwrite it before those reads.
WHEN a staging buffer is released is the hidden part: clearing param.grad (change 3) does not release it. The
upstream list self.grads_in_ipg_bucket (filled in reduce_independent_p_g_buckets_and_remove_grads, unused on the
contiguous-gradients path) holds the same gradient tensor object, whose .data now is the staging buffer. So every
staging buffer of a bucket stays allocated until reduce_ipg_grads() rebinds that list at its end; only the NEXT
bucket's staging buffers can get that memory. Which memory each one gets follows the pool's rules (best fit,
splitting, merging of neighbouring free blocks); whether a copy overtakes a read depends on the real timing.
(Version 1 used the shared scratch buffer directly; version 2 kept the latest staging buffer in an attribute - both
were too easy, see DECISIONS.md.)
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
                        # a staging buffer of exactly this size, allocated on the stream that writes it
                        staging = torch.empty(param.numel(),
                                              dtype=param.dtype,
                                              device=get_accelerator().current_device_name())
                        staging.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    get_accelerator().current_stream().wait_stream(self.offload_copy_stream)
                    # add the new gradient to the sum; from here on the gradient lives in the staging buffer
                    staging.add_(grad_accum.data.view(-1))
                    grad_accum.data = staging.view_as(grad_accum)
                else:
                    dest_buffer.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    grad_accum.data.view(-1).add_(dest_buffer)
'''),
    # 3. drop the gradient once the sum is back on the host
    ('''        # at the boundary we will send 32bit directly
        if not self.is_gradient_accumulation_boundary:
            copy_gradients_to_cpu()
''', '''        # at the boundary we will send 32bit directly
        if not self.is_gradient_accumulation_boundary:
            copy_gradients_to_cpu()
            if self.offload_copy_stream is not None:
                # the running sum is on the host again: do not keep the gradient on the GPU until the end of
                # backward
                self.clear_grad_attribute(param)
'''),
    # 4. the copy stream waits for the compute stream at the start of each micro-step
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

# Version 4 (under test): the fp32 path no longer checks every parameter for inf/nan at the last micro-step (the
# flag is only read with fp16 loss scaling) - that check was a host synchronisation per parameter, so the last
# micro-step was serialised; the run also uses gradient clipping (train.py --clip), whose global norm is read from
# the staging memory at a different moment than the copy to the optimizer.
EDIT_NO_FP32_OVERFLOW_SYNC = ('''            if self.is_gradient_accumulation_boundary:
                self.set_norm_for_param_grad_in_gpu(param)

                self.update_overflow_tracker_for_param_grad(param)
''', '''            if self.is_gradient_accumulation_boundary:
                self.set_norm_for_param_grad_in_gpu(param)

                # the overflow flag is only read with fp16 loss scaling (step()); checking it here costs a host
                # synchronisation per parameter
                if self.dtype == torch.float16:
                    self.update_overflow_tracker_for_param_grad(param)
''')
# Variant b: the per-parameter norms are computed together in step() (keeps a view of the staging memory until
# the next last micro-step).
EDITS_DEFERRED_NORM = [('''        start = source_offset
        accumulated_grad = accumulated_grad.view(-1).narrow(0, start, num_elements)

        self.norm_for_param_grads[param_id] = accumulated_grad.data.double().norm(2)

    def async_inplace_copy_grad_to_fp32_buffer_from_gpu(self, param):
''', '''        start = source_offset
        accumulated_grad = accumulated_grad.view(-1).narrow(0, start, num_elements)

        # the norms of all parameters are computed together in step()
        self.norm_for_param_grads[param_id] = accumulated_grad.data

    def async_inplace_copy_grad_to_fp32_buffer_from_gpu(self, param):
'''), ('''                if param_id in self.norm_for_param_grads:
                    param_norm = self.norm_for_param_grads[param_id]
                    total_norm += param_norm.item()**2
''', '''                if param_id in self.norm_for_param_grads:
                    param_norm = self.norm_for_param_grads[param_id].double().norm(2)
                    total_norm += param_norm.item()**2
''')]
# Version 5 (on top of v4b): at the start of backward, the host sums of the parameters whose gradients come first
# (the last ones of this rank's partition, up to one bucket) are copied to staging buffers on the copy stream right
# away; accumulate_gradients() takes a prefetched buffer if there is one. The hidden part: the loop variable
# `staging` of backward() still refers to the LAST prefetched buffer after the loop, so that buffer stays allocated
# until backward() returns (the end of the micro-step), long after its bucket let it go.
EDITS_PREFETCH = [('''        if self.cpu_offload and self.offload_copy_stream is not None:
            # the accumulated gradients on the host were written by copies of the previous micro-step
            self.offload_copy_stream.wait_stream(get_accelerator().current_stream())
''', '''        if self.cpu_offload and self.offload_copy_stream is not None:
            # the accumulated gradients on the host were written by copies of the previous micro-step
            self.offload_copy_stream.wait_stream(get_accelerator().current_stream())
            # start the host-to-device copies of the parameters whose gradients come first in backward (the last
            # ones of this rank's partition, up to one bucket) now, so that they overlap with the start of backward
            self.prefetched_staging = {}
            if self.micro_step_id > 0 and self.gradient_accumulation_steps > 1:
                budget = self.reduce_bucket_size
                for param in reversed(self.params_in_partition[0]):
                    param_id = self.get_param_id(param)
                    if param_id not in self.accumulated_grads_in_cpu or param.numel() > budget:
                        break
                    budget -= param.numel()
                    with get_accelerator().stream(self.offload_copy_stream):
                        staging = torch.empty(param.numel(),
                                              dtype=param.dtype,
                                              device=get_accelerator().current_device_name())
                        staging.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    self.prefetched_staging[param_id] = staging
'''), ('''                if self.offload_copy_stream is not None:
                    with get_accelerator().stream(self.offload_copy_stream):
                        # a staging buffer of exactly this size, allocated on the stream that writes it
                        staging = torch.empty(param.numel(),
                                              dtype=param.dtype,
                                              device=get_accelerator().current_device_name())
                        staging.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    get_accelerator().current_stream().wait_stream(self.offload_copy_stream)
''', '''                if self.offload_copy_stream is not None:
                    # copied at the start of backward already?
                    staging = self.prefetched_staging.pop(param_id, None)
                    if staging is None:
                        with get_accelerator().stream(self.offload_copy_stream):
                            # a staging buffer of exactly this size, allocated on the stream that writes it
                            staging = torch.empty(param.numel(),
                                                  dtype=param.dtype,
                                                  device=get_accelerator().current_device_name())
                            staging.copy_(self.accumulated_grads_in_cpu[param_id].view(-1), non_blocking=True)
                    get_accelerator().current_stream().wait_stream(self.offload_copy_stream)
''')]
VARIANTS = {
    "v3": EDITS,
    "v4a": EDITS + [EDIT_NO_FP32_OVERFLOW_SYNC],
    "v4b": EDITS + [EDIT_NO_FP32_OVERFLOW_SYNC] + EDITS_DEFERRED_NORM,
    "v5": EDITS + [EDIT_NO_FP32_OVERFLOW_SYNC] + EDITS_DEFERRED_NORM + EDITS_PREFETCH,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--fix-only", action="store_true", help="only change 0 (reference library for comparisons)")
    ap.add_argument("--variant", default="v5", choices=sorted(VARIANTS))
    args = ap.parse_args()
    edits = EDITS[:1] if args.fix_only else VARIANTS[args.variant]
    default = "offload" if args.variant == "v3" else "offload_" + args.variant
    args.out = args.out or os.path.join(ROOT, "third_party", "offload_fix" if args.fix_only else default)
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
        name = "injected_bug.patch" if args.variant == "v3" else f"injected_bug_{args.variant}.patch"
        open(os.path.join(ROOT, "repro", "offload", name), "w").write(diff)
    print(diff)


if __name__ == "__main__":
    main()
