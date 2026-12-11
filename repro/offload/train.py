"""Train a small Transformer language model with DeepSpeed ZeRO stage 2 on several GPUs, optimizer on the CPU.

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
    ap.add_argument("--overlap", type=int, required=True, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=20, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=3, help="gradient_accumulation_steps (micro-batches per step)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--bucket", type=int, default=600000, help="reduce_bucket_size (elements)")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient_clipping (0: off)")
    ap.add_argument("--untied", action="store_true", help="output projection with its own weight")
    ap.add_argument("--out", required=True, help="output directory for this run")
    # >>> recorder
    ap.add_argument("--trace", action="store_true", help="record a GPU trace (every rank) into OUT/trace")
    ap.add_argument("--validate", action="store_true",
                    help="separate validation run: also save every rank's own gradients and the averaged "
                    "gradients of every step into OUT/validate (adds GPU copies, so never used for the task's run)")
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

    # Same initial weights on every rank; different data on every rank.
    model = TinyLM(tied=not args.untied)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    # >>> recorder
    if recorder is not None:
        recorder.param_names = {id(p): name for name, p in model.named_parameters()}
    vstore = None
    if args.validate:
        # Keep a private copy of every gradient this rank computes. The hook has
        # to run before DeepSpeed's own hook on the same autograd node, so the
        # model is moved to the GPU here (DeepSpeed would do it a moment later)
        # and the hooks are registered before DeepSpeed is initialised.
        model.to(device)
        # The copies go into memory that is allocated once, here, and never freed. (A fresh allocation
        # per copy would be handed memory that the library has just freed while work on it is still
        # queued - the copy would then be damaged by the very problem under study. This happened.)
        # One room per micro-batch; copied to the host only after the last step, so the validation adds no
        # host synchronisation inside a step.
        vstore = {"nodes": [], "micro": 0, "handed": [], "global_norm": [], "param_norm": [], "clip": args.clip,
                  "room": [{name: torch.empty_like(p) for name, p in model.named_parameters()}
                           for _ in range(args.steps * args.accum)]}
        for name, p in model.named_parameters():
            node = p.expand_as(p).grad_fn.next_functions[0][0]

            def keep(*_unused, name=name, p=p):
                vstore["room"][vstore["micro"]][name].copy_(p.grad.detach())

            node.register_hook(keep)
            vstore["nodes"].append(node)
    # <<< recorder

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch,
        "gradient_accumulation_steps": args.accum,
        "steps_per_print": 10**9,
        "zero_allow_untested_optimizer": True,
        "gradient_clipping": args.clip,
        "zero_force_ds_cpu_optimizer": False,
        "zero_optimization": {
            "stage": 2,
            "overlap_comm": bool(args.overlap),
            "contiguous_gradients": True,
            "reduce_bucket_size": args.bucket,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
        },
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    # >>> recorder
    if vstore is not None:
        # What the optimizer (on the CPU) is given: this rank's partition of the gradient, taken at the moment
        # the optimizer reads it.
        zopt = engine.optimizer
        inner_step = zopt.optimizer.step

        def step_and_keep(*a, **k):
            # (after the library's clipping: global_norm and clip give the factor it used)
            vstore["handed"].append([pp.grad.detach().clone() for g in zopt.optimizer.param_groups for pp in g["params"]])
            vstore["global_norm"].append(float(zopt._global_grad_norm))
            # norm of this rank's part of every parameter, as the library computed it (a scalar, or the stored
            # view of the staging memory whose norm the library takes in step())
            vstore["param_norm"].append({
                names[id(pp)]: float(v if v.numel() == 1 else v.double().norm(2))
                for group in zopt.params_in_partition for pp in group
                for v in [zopt.norm_for_param_grads[zopt.get_param_id(pp)]]})
            return inner_step(*a, **k)

        zopt.optimizer.step = step_and_keep
        names = {id(p): name for name, p in model.named_parameters()}
        vstore["position"] = {names[id(p)]: list(zopt.grad_position[zopt.get_param_id(p)])
                              for group in zopt.params_in_partition for p in group}
    # <<< recorder

    # Synthetic sequences: every token is a fixed permutation of the previous one; the first token is random.
    g = torch.Generator().manual_seed(1000 + rank)
    perm = torch.randperm(model.vocab, generator=torch.Generator().manual_seed(7))
    n_micro = args.steps * args.accum
    seq = torch.empty(n_micro, args.batch, model.context + 1, dtype=torch.long)
    seq[:, :, 0] = torch.randint(model.vocab, (n_micro, args.batch), generator=g)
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

        emit(f"config: world_size={world} model=TinyLM parameters={sum(p.numel() for p in model.parameters())} "
             f"batch={args.batch} lr={args.lr} zero_stage=2 overlap_comm={bool(args.overlap)} "
             f"contiguous_gradients=True reduce_bucket_size={args.bucket} offload_optimizer=cpu "
             f"gradient_accumulation_steps={args.accum} gradient_clipping={args.clip}")

    # >>> recorder
    if recorder is not None:
        recorder.start()
    # <<< recorder

    for step in range(args.steps):
        # >>> recorder
        if recorder is not None:
            recorder.mark_step(step)
        # <<< recorder
        losses = []
        for micro in range(args.accum):
            k = step * args.accum + micro
            # >>> recorder
            if recorder is not None:
                recorder.micro = k
            if vstore is not None:
                vstore["micro"] = k
            # <<< recorder
            loss = engine(xs[k], ys[k])
            engine.backward(loss)
            engine.step()  # steps the optimizer after the last micro-batch of the step only
            losses.append(loss)
        if rank == 0:
            norm = sum(p.detach().double().pow(2).sum().item() for p in model.parameters())**0.5
            emit(f"step {step:03d} | loss {sum(l.item() for l in losses) / len(losses):.9f} | weight_norm {norm:.9f}"
                 f" | grad_norm {float(engine.get_global_grad_norm()):.9f}")

    # >>> recorder
    if recorder is not None:
        recorder.stop()
        recorder.save(os.path.join(args.out, "trace"))
    if recorder is not None and rank == 0:
        # which modules of the library were actually loaded (used to decide which source files the task ships)
        import json
        with open(os.path.join(args.out, "loaded_modules.json"), "w") as f:
            json.dump(sorted(m for m in sys.modules if m == "deepspeed" or m.startswith("deepspeed.")), f)
    if vstore is not None:
        os.makedirs(os.path.join(args.out, "validate"), exist_ok=True)
        torch.save({"local": [{n: t.cpu() for n, t in room.items()} for room in vstore["room"]],
                    "handed": vstore["handed"], "position": vstore["position"], "accum": args.accum,
                    "global_norm": vstore["global_norm"], "param_norm": vstore["param_norm"], "clip": args.clip},
                   os.path.join(args.out, "validate", f"rank{rank}.pt"))
    # <<< recorder

    if rank == 0:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name, p in sorted(model.named_parameters()):
            emit(f"final {name} sha {tensor_digest(p)}")
        log.close()


if __name__ == "__main__":
    main()
