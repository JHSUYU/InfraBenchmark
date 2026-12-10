"""Train a small Transformer language model with Fleetrain Shard stage 1 on several GPUs.

Launched with torchrun (one process per GPU). Rank 0 writes a text log and a
file with the final weights so that separate runs can be compared bit by bit.

No sleeps or artificial delays anywhere: timing is whatever the GPUs do.
"""
import argparse
import hashlib
import os

import torch

import fleetrain
from fleetrain import comm as dist

from model import TinyLM


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap", type=int, required=True, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--bucket", type=int, default=262144, help="sync_chunk_numel (elements)")
    ap.add_argument("--out", required=True, help="output directory for this run")
    args = ap.parse_args()


    torch.use_deterministic_algorithms(True)
    fleetrain.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    # Same initial weights on every rank; different data on every rank.
    model = TinyLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    ft_config = {
        "micro_batch_per_device": args.batch,
        "gradient_accumulation_steps": 1,
        "report_every_steps": 10**9,
        "shard_allow_untested_optimizer": True,
        "shard_optimization": {
            "stage": 1,
            "async_grad_sync": bool(args.overlap),
            "packed_grads": True,
            "sync_chunk_numel": args.bucket,
        },
    }
    engine, _, _, _ = fleetrain.initialize(model=model, optimizer=optimizer, config=ft_config)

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

        emit(f"config: world_size={world} model=TinyLM parameters={sum(p.numel() for p in model.parameters())} "
             f"batch={args.batch} lr={args.lr} shard_stage=1 async_grad_sync={bool(args.overlap)} "
             f"packed_grads=True sync_chunk_numel={args.bucket}")


    for step in range(args.steps):
        loss = engine(xs[step], ys[step])
        engine.backward(loss)
        engine.step()
        if rank == 0:
            norm = sum(p.detach().double().pow(2).sum().item() for p in model.parameters())**0.5
            emit(f"step {step:03d} | loss {loss.item():.9f} | weight_norm {norm:.9f}")


    if rank == 0:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name, p in sorted(model.named_parameters()):
            emit(f"final {name} sha {tensor_digest(p)}")
        log.close()


if __name__ == "__main__":
    main()
