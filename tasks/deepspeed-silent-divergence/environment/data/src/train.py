"""Train a small residual MLP with DeepSpeed ZeRO stage 1 on several GPUs.

Launched with torchrun (one process per GPU). Rank 0 writes a text log and a
file with the final weights so that separate runs can be compared bit by bit.

No sleeps or artificial delays anywhere: timing is whatever the GPUs do.
"""
import argparse
import hashlib
import os

import torch

import deepspeed
from deepspeed import comm as dist

from model import MixedMLP


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap", type=int, required=True, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--bucket", type=int, default=150000, help="reduce_bucket_size (elements)")
    ap.add_argument("--out", required=True, help="output directory for this run")
    args = ap.parse_args()


    torch.use_deterministic_algorithms(True)
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    # Same initial weights on every rank; different data on every rank.
    model = MixedMLP()
    in_dim, out_dim = model.in_proj.in_features, model.head.out_features
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch,
        "gradient_accumulation_steps": 1,
        "steps_per_print": 10**9,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": 1,
            "overlap_comm": bool(args.overlap),
            "contiguous_gradients": True,
            "reduce_bucket_size": args.bucket,
        },
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)

    g = torch.Generator().manual_seed(1000 + rank)
    teacher = torch.randn(in_dim, out_dim, generator=torch.Generator().manual_seed(7)) / in_dim**0.5
    xs = torch.randn(args.steps, args.batch, in_dim, generator=g)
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

        emit(f"config: world_size={world} model=MixedMLP parameters={sum(p.numel() for p in model.parameters())} "
             f"batch={args.batch} lr={args.lr} zero_stage=1 overlap_comm={bool(args.overlap)} "
             f"contiguous_gradients=True reduce_bucket_size={args.bucket}")


    for step in range(args.steps):
        loss = engine(xs[step], ys[step])
        engine.backward(loss)
        engine.step()
        if rank == 0:
            norms = " ".join(f"{p.detach().double().norm().item():.6f}" for p in model.parameters() if p.dim() == 2)
            emit(f"step {step:03d} | loss {loss.item():.9f} | norm_of_each_weight_matrix {norms}")


    if rank == 0:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name, p in model.named_parameters():
            emit(f"final {name} sha {tensor_digest(p)}")
        log.close()


if __name__ == "__main__":
    main()
