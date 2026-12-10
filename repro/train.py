"""Train the small residual MLP with DeepSpeed ZeRO stage 1 on several GPUs.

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

from model import ResidualStack


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap", type=int, required=True, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8.0)
    ap.add_argument("--out", required=True, help="output directory for this run")
    # >>> recorder
    ap.add_argument("--trace", action="store_true", help="record a GPU trace (every rank) into OUT/trace")
    # <<< recorder
    args = ap.parse_args()

    # >>> recorder
    recorder = None
    if args.trace:
        # Must be installed before the distributed backend is created.
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from tracer.recorder import Recorder
        recorder = Recorder(int(os.environ.get("RANK", "0")))
        recorder.install()
    # <<< recorder

    torch.use_deterministic_algorithms(True)
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    # Same initial weights on every rank; different data on every rank.
    model = ResidualStack(args.layers, args.dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    # One block (weight + bias) per reduce bucket.
    bucket = args.dim * args.dim + args.dim
    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch,
        "gradient_accumulation_steps": 1,
        "steps_per_print": 10**9,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": 1,
            "overlap_comm": bool(args.overlap),
            "contiguous_gradients": True,
            "reduce_bucket_size": bucket,
        },
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)

    g = torch.Generator().manual_seed(1000 + rank)
    teacher = torch.randn(args.dim, args.dim, generator=torch.Generator().manual_seed(7)) / args.dim**0.5
    xs = torch.randn(args.steps, args.batch, args.dim, generator=g)
    ys = torch.sin(xs @ teacher) * (1.0 + 0.25 * rank)
    xs, ys = xs.to(device), ys.to(device)

    log = None
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, "train.log"), "w")

        def emit(line):
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        emit(f"config: world_size={world} layers={args.layers} dim={args.dim} batch={args.batch} "
             f"lr={args.lr} zero_stage=1 overlap_comm={bool(args.overlap)} "
             f"contiguous_gradients=True reduce_bucket_size={bucket}")

    # >>> recorder
    if recorder is not None:
        recorder.start()
    # <<< recorder

    for step in range(args.steps):
        # >>> recorder
        if recorder is not None:
            recorder.mark_step(step)
        # <<< recorder
        loss = engine(xs[step], ys[step])
        engine.backward(loss)
        engine.step()
        if rank == 0:
            norms = " ".join(f"{blk.weight.detach().double().norm().item():.6f}" for blk in model.blocks)
            emit(f"step {step:03d} | loss {loss.item():.9f} | weight_norm_per_block {norms}")

    # >>> recorder
    if recorder is not None:
        recorder.stop()
        recorder.save(os.path.join(args.out, "trace"))
    # <<< recorder

    if rank == 0:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for k, blk in enumerate(model.blocks):
            emit(f"final block {k:02d} weight_sha {tensor_digest(blk.weight)} bias_sha {tensor_digest(blk.bias)}")
        log.close()


if __name__ == "__main__":
    main()
