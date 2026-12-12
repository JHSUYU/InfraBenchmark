"""Train a small Transformer language model with DeepSpeed ZeRO stage 3 on several GPUs.

Launched with torchrun (one process per GPU). Rank 0 writes a text log and a
file with the final weights so that separate runs can be compared bit by bit.

No sleeps or artificial delays anywhere: timing is whatever the GPUs do.
"""
import argparse
import hashlib
import os
import sys

import torch

import deepspeed
from deepspeed import comm as dist

from model import TinyLM


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefetch", type=int, default=0, help="stage3_prefetch_bucket_size (elements)")
    ap.add_argument("--reuse", type=int, default=0, help="stage3_max_reuse_distance (elements)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--bucket", type=int, default=600000, help="reduce_bucket_size (elements)")
    ap.add_argument("--persist", type=int, default=30000,
                    help="stage3_param_persistence_threshold (elements): smaller parameters stay gathered")
    ap.add_argument("--out", required=True, help="output directory for this run")
    # >>> recorder
    ap.add_argument("--trace", action="store_true", help="record a GPU trace (every rank) into OUT/trace")
    ap.add_argument("--validate", action="store_true",
                    help="separate validation run: also save, for every step, every rank's own gradients and its "
                    "part of the weights into OUT/validate (adds copies and host waits, so never used for the "
                    "task's run)")
    # <<< recorder
    args = ap.parse_args()

    # >>> recorder
    recorder = None
    if args.trace:
        # Must be installed before the distributed backend is created.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        from tracer.recorder import Recorder
        recorder = Recorder(int(os.environ.get("RANK", "0")))
        recorder.install()
    # <<< recorder

    torch.use_deterministic_algorithms(True)
    # deterministic kernels only; skip the extra fill of newly created tensors (it costs time)
    torch.utils.deterministic.fill_uninitialized_memory = False
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch,
        "gradient_accumulation_steps": 1,
        "steps_per_print": 10**9,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": 3,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": args.bucket,
            "stage3_prefetch_bucket_size": args.prefetch,
            "stage3_max_reuse_distance": args.reuse,
            "stage3_param_persistence_threshold": args.persist,
        },
    }
    # The parameters are split across the ranks as they are created (no rank ever holds the whole model).
    with deepspeed.zero.Init(config_dict_or_path=ds_config):
        model = TinyLM(init=False)
    # nn.MultiheadAttention reads the weights of its out_proj directly, not through out_proj's forward: fetch and
    # release all of an attention layer's parameters together
    deepspeed.utils.set_z3_leaf_modules(model, [torch.nn.MultiheadAttention])
    # Same initial weights on every rank; different data on every rank.
    with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
        model.reset_parameters()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    # >>> recorder
    if recorder is not None:
        recorder.param_names = {id(p): name for name, p in model.named_parameters()}
        # Internal only (fairness study): every look into the library's kept-buffer pool - each kept buffer looked
        # at on the way (with the answer of its event.query()) and the buffer handed out.
        from deepspeed.runtime.zero import partition_parameters as _pp
        if hasattr(_pp, "_take_empty_buffer"):
            _orig_take = _pp._take_empty_buffer

            def _take(numel):
                if recorder._prof is None:
                    return _orig_take(numel)
                looked = []
                for buffer, event in reversed(_pp.empty_buffers):
                    if buffer.numel() >= numel:
                        done = event.query()
                        looked.append({"range": recorder._access(buffer), "numel": buffer.numel(),
                                       "event": recorder._events.get(event.cuda_event), "done": done})
                        if done:
                            break
                out = _orig_take(numel)
                got = getattr(out, "tensor", out)  # (version 8: a _GatherBuffer)
                recorder._add("pool_take", numel=numel, looked=looked,
                              got=recorder._access(got) if got is not None else None)
                return out

            _pp._take_empty_buffer = _take
        if hasattr(_pp, "_put_back"):
            # version 8: every time a kept buffer goes on the pool (at the release, or when the gather handle that
            # holds it is gone)
            _orig_put = _pp._put_back

            def _put(buffer, event):
                if recorder._prof is not None:
                    recorder._add("pool_put", range=recorder._access(buffer),
                                  event=recorder._events.get(event.cuda_event))
                return _orig_put(buffer, event)

            _pp._put_back = _put
    vstore = None
    if args.validate:
        # Keep a private copy of every gradient this rank computes. The hook has
        # to run before DeepSpeed's own hook on the same autograd node, so it is
        # registered before DeepSpeed is initialised.
        # The copies go into memory that is allocated once, here, and never freed. (A fresh allocation
        # per copy would be handed memory that the library has just freed while work on it is still
        # queued - the copy would then be damaged by the very problem under study. This happened.)
        vstore = {"nodes": [], "step": 0, "weights": [],
                  "room": [{name: torch.empty(p.ds_shape, dtype=p.dtype, device=device) for name, p in model.named_parameters()}
                           for _ in range(args.steps)]}
        # (registered while the parameters are whole, as the library does for its own hooks: the autograd node
        # remembers the shape the parameter had when it was created)
        with deepspeed.zero.GatheredParameters(list(model.parameters())):
            for name, p in model.named_parameters():
                node = p.expand_as(p).grad_fn.next_functions[0][0]

                def keep(*_unused, name=name, p=p):
                    vstore["room"][vstore["step"]][name].copy_(p.grad.detach())

                node.register_hook(keep)
                vstore["nodes"].append(node)
    # <<< recorder

    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    # >>> recorder
    if vstore is not None:
        # Also keep what the bucket buffer holds for every parameter when the bucket is reduced (copied on the
        # reduce stream, right before the reduction reads the bucket; into memory allocated once, here).
        zopt = engine.optimizer
        names = {id(p): name for name, p in model.named_parameters()}
        vstore["bucket"] = [{name: torch.full(p.ds_shape, float("nan"), dtype=p.dtype, device=device)
                             for name, p in model.named_parameters()} for _ in range(args.steps)]
        mangled = "_DeepSpeedZeroOptimizer_Stage3__reduce_and_partition_ipg_grads"
        orig_reduce = getattr(zopt, mangled)

        def reduce_and_keep(*a, **k):
            with torch.cuda.stream(zopt.reduce_and_partition_stream):
                for p in zopt.params_in_ipg_bucket:
                    vstore["bucket"][vstore["step"]][names[id(p)]].copy_(p.grad.detach().view(p.ds_shape))
            return orig_reduce(*a, **k)

        setattr(zopt, mangled, reduce_and_keep)
    # <<< recorder

    # Synthetic sequences: every token is a fixed permutation of the previous one; the first token is random.
    g = torch.Generator().manual_seed(1000 + rank)
    perm = torch.randperm(model.vocab, generator=torch.Generator().manual_seed(7))
    seq = torch.empty(args.steps, args.batch, model.context + 1, dtype=torch.long)
    seq[:, :, 0] = torch.randint(model.vocab, (args.steps, args.batch), generator=g)
    for t in range(model.context):
        seq[:, :, t + 1] = perm[seq[:, :, t]]
    xs, ys = seq[:, :, :-1].to(device), seq[:, :, 1:].to(device)

    log = None
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, "train.log"), "w")

        def emit(line):
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        emit(f"config: world_size={world} model=TinyLM parameters={sum(p.ds_numel for p in model.parameters())} "
             f"batch={args.batch} lr={args.lr} zero_stage=3 prefetch_bucket_size={args.prefetch} "
             f"max_reuse_distance={args.reuse} reduce_bucket_size={args.bucket} "
             f"param_persistence_threshold={args.persist}")

    # >>> recorder
    if recorder is not None:
        recorder.start()
    if vstore is not None or recorder is not None:
        # the caching allocator's own log of every allocation and free (size, stream; no call stacks). It only
        # records: where memory goes is decided exactly as without it.
        torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python", max_entries=4000000)
    # <<< recorder

    # >>> recorder
    saved_hooks = None
    if recorder is not None:
        saved_hooks = recorder.saved_tensor_hooks(dict(model.named_parameters()))
    # <<< recorder
    for step in range(args.steps):
        # >>> recorder
        if recorder is not None:
            recorder.mark_step(step)
        if vstore is not None:
            vstore["step"] = step
            # this rank's part of every weight at the start of the step (host copy: waits for the GPU)
            vstore["weights"].append({name: p.ds_tensor.detach().cpu().clone() for name, p in model.named_parameters()})
        if saved_hooks is not None:
            saved_hooks.__enter__()
        # <<< recorder
        loss = engine(xs[step], ys[step])
        # >>> recorder
        if saved_hooks is not None:
            saved_hooks.__exit__(None, None, None)
        # <<< recorder
        engine.backward(loss)
        engine.step()
        if rank == 0:
            emit(f"step {step:03d} | loss {loss.item():.9f}")

    # >>> recorder
    if recorder is not None:
        recorder.stop()
        recorder.save(os.path.join(args.out, "trace"))
    if recorder is not None:
        import pickle
        with open(os.path.join(args.out, "trace", f"rank{rank}.allocator.pickle"), "wb") as f:
            pickle.dump(torch.cuda.memory._snapshot()["device_traces"], f)
    if recorder is not None and rank == 0:
        # which modules of the library were actually loaded (used to decide which source files the task ships)
        import json
        with open(os.path.join(args.out, "loaded_modules.json"), "w") as f:
            json.dump(sorted(m for m in sys.modules if m == "deepspeed" or m.startswith("deepspeed.")), f)
    if vstore is not None:
        os.makedirs(os.path.join(args.out, "validate"), exist_ok=True)
        import pickle
        with open(os.path.join(args.out, "validate", f"rank{rank}.allocator.pickle"), "wb") as f:
            pickle.dump(torch.cuda.memory._snapshot()["device_traces"], f)
        torch.cuda.memory._record_memory_history(enabled=None)
        torch.save({"local": [{n: t.cpu() for n, t in room.items()} for room in vstore["room"]],
                    "bucket": [{n: t.cpu() for n, t in room.items()} for room in vstore["bucket"]],
                    "weights": vstore["weights"]},os.path.join(args.out, "validate", f"rank{rank}.pt"))
    # <<< recorder

    import deepspeed as _ds
    with _ds.zero.GatheredParameters(list(model.parameters())):
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        digests = {name: tensor_digest(p) for name, p in sorted(model.named_parameters())}
    if rank == 0:
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name in sorted(digests):
            emit(f"final {name} sha {digests[name]}")
        log.close()


if __name__ == "__main__":
    main()
