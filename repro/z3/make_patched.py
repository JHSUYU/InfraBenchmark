"""Make the library copy with the injected bug of task 2 (ZeRO stage 3), version 16.

usage: make_patched.py [--out third_party/z3]     -> OUT/deepspeed/...  and writes repro/z3/injected_bug.patch

The installed package (.venv, deepspeed 0.14.2) is not touched, and PyTorch is not touched at all.

This bug does NOT exist upstream. It was written for the benchmark. Versions up to 9 kept released buffers in a
pool written in Python (agents simulated it line by line); version 10 dropped record_stream() for gathered
parameters (the race almost never showed in a traced run: the compute stream never lags). See DECISIONS.md.

  1. (version 13) __add_grad_to_ipg_bucket() still calls record_stream() on the gradient it copies into the bucket
     buffer, but with the stream that produced the gradient (taken before the `with stream(reduce stream)` block,
     where upstream takes the current stream inside it, the reduce stream). That stream is the block's own
     allocation stream, and PyTorch's caching allocator ignores a recorded use on the allocation stream
     (CUDACachingAllocator recordStream: "ignore uses on the allocation stream"), so nothing protects the gradient:
     the copy is queued on the reduce stream, which waits behind the reduce-scatter of the previous bucket; the
     gradient memory goes back to the compute stream's pool, and the compute stream's next allocations can get it
     and write into it before the copy has read it. (Versions 11-12 simply dropped the call; every pilot spotted
     the missing line.)
  2. (version 12) A full bucket is reduced at once, in the hook of the gradient that filled it, instead of when the
     next gradient arrives (reduce_independent_p_g_buckets_and_remove_grads).
  3. (version 12) Each bucket gets a buffer of its own: when a bucket that used the buffer is reduced, the buffer is
     handed to the reduce stream (record_stream) and the next bucket gets a new one, allocated right after the
     reduction is queued - on the stream that is current there, the compute stream (__reduce_and_partition_ipg_grads).
     Correct in itself. Its effect: a new buffer is taken from the compute stream's pool inside the gradient hook,
     right after the gradient was copied out. The copied-out gradient is not free yet at that moment: the autograd
     engine passes the incoming gradient to the hook (its arguments, `*notneeded`) and keeps it until the hook
     returns, so the new buffer cannot get that memory; the gradient's memory is free only after the hook.
  4. (version 14) The ZeRO-3 linear layer (runtime/zero/linear.py, used for every nn.Linear and F.linear of the
     model) computes the weight gradient as (input^T @ grad_output)^T instead of grad_output^T @ input: the same
     product, but returned as a transposed view. PyTorch's AccumulateGrad keeps an incoming gradient as .grad only
     if its strides match the parameter's ("gradient layout contract"); otherwise it stores a contiguous copy. So
     for fc1 / fc2 there are two blocks: the matmul output, which the autograd engine (and the hook's arguments)
     hold until the hook returns, and the copy that is .grad, which the bucket copy reads and which nothing holds
     after `param.grad.data = ...`: it is free at that line, before the hook allocates the next bucket buffer.
  5. (version 16) DeepSpeedZeroOptimizer_Stage3.backward() starts every backward pass with a fresh bucket buffer,
     made the way stage 1/2's backward() makes its buffers: `buf_0 = torch.empty(...)`, then
     `self.__ipg_bucket_flat_buffer = buf_0`. Correct in itself. But `buf_0` is a local of backward(), whose frame
     lives until loss.backward() and all its hooks have returned: when the first bucket is reduced and the hook
     replaces the attribute by a new buffer (edit 3), this first buffer is NOT freed; it stays taken during the
     whole backward pass and is freed when backward() returns (once the reduce stream is past that point). A reader
     who takes it as freed after its reduction (as every later buffer is) lets later gradients use that block.
     (Task 1's trap, the local `buf_0` of stage 1/2's backward(), and task 3's loop variable fooled every pilot.
     Version 15 held the PREVIOUS pass's buffer in a local instead: it changed almost no answer, as nothing competes
     for memory at the very start of backward.)
No sleeps, no artificial delays.
"""
import argparse
import difflib
import importlib.util
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S3 = "runtime/zero/stage3.py"
LIN = "runtime/zero/linear.py"

EDITS = {
    S3: [
        # 1. the gradient's stream use is recorded for the stream that produced it (a no-op in PyTorch: a use on the
        #    block's own allocation stream is ignored) instead of the reduce stream that reads it
        ('''    def __add_grad_to_ipg_bucket(self, param: Parameter) -> None:
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.wait_stream(get_accelerator().default_stream())
''', '''    def __add_grad_to_ipg_bucket(self, param: Parameter) -> None:
        grad_stream = get_accelerator().current_stream()
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.wait_stream(grad_stream)
'''),
        ('''                new_grad_tensor.copy_(param.grad, non_blocking=True)
                if not get_accelerator().is_synchronized_device():
                    param.grad.record_stream(get_accelerator().current_stream())
                param.grad.data = new_grad_tensor
''', '''                new_grad_tensor.copy_(param.grad, non_blocking=True)
                if not get_accelerator().is_synchronized_device():
                    param.grad.record_stream(grad_stream)
                param.grad.data = new_grad_tensor
'''),
        # 2. a full bucket is reduced right away
        ('''            self.__reduce_and_partition_ipg_grads()

        self.__add_grad_to_ipg_bucket(param)
''', '''            self.__reduce_and_partition_ipg_grads()

        self.__add_grad_to_ipg_bucket(param)

        # a full bucket is reduced at once instead of when the next gradient arrives, which can be much later
        if self.elements_in_ipg_bucket >= self.reduce_bucket_size:
            self.__reduce_and_partition_ipg_grads()
'''),
        # 3. every bucket gets a buffer of its own; the reduced one is handed to the reduce stream
        ('''            self.partition_grads(self.params_in_ipg_bucket, grad_partitions)

            self.params_in_ipg_bucket.clear()

            if not get_accelerator().handles_memory_backpressure():
                event = get_accelerator().Event()
                event.record()
                self.param_reduce_events.append(event)
''', '''            self.partition_grads(self.params_in_ipg_bucket, grad_partitions)

            # The reduce stream still has to read this bucket's buffer: it keeps it until it is done, and the next
            # bucket gets a buffer of its own, so that its copies do not have to wait for this reduction.
            used_buffer = any(p.ds_numel <= self.reduce_bucket_size for p in self.params_in_ipg_bucket)
            if used_buffer:
                self.__ipg_bucket_flat_buffer.record_stream(get_accelerator().current_stream())

            self.params_in_ipg_bucket.clear()

            if not get_accelerator().handles_memory_backpressure():
                event = get_accelerator().Event()
                event.record()
                self.param_reduce_events.append(event)

        if used_buffer:
            self.__ipg_bucket_flat_buffer = torch.empty(self.reduce_bucket_size,
                                                        dtype=self.dtype,
                                                        device=get_accelerator().current_device_name())
'''),
        # 5. (version 16) every backward pass starts with a fresh bucket buffer, made as a local of backward() (as
        #    stage 1/2 does): the local keeps it alive until the whole backward pass has returned
        ('''        see_memory_usage(f"Before backward", force=False)

        if self.custom_loss_scaler:
''', '''        see_memory_usage(f"Before backward", force=False)

        if self.contiguous_gradients:
            buf_0 = torch.empty(self.reduce_bucket_size,
                                dtype=self.dtype,
                                device=get_accelerator().current_device_name())
            self.__ipg_bucket_flat_buffer = buf_0

        if self.custom_loss_scaler:
'''),
    ],
    # 4. (version 14) the weight gradient is computed as the transpose of input^T @ grad_output: the same numbers,
    #    but a transposed view, which autograd's AccumulateGrad does not keep as .grad (gradient layout contract)
    LIN: [
        ('''                grad_weight = grad_output.reshape(-1,
                                                  grad_output.shape[-1]).t().matmul(input.reshape(-1, input.shape[-1]))
            else:
                grad_weight = grad_output.t().matmul(input)
''', '''                grad_weight = input.reshape(-1, input.shape[-1]).t().matmul(grad_output.reshape(
                    -1, grad_output.shape[-1])).t()
            else:
                grad_weight = input.t().matmul(grad_output).t()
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
