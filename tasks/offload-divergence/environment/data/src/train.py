"""Train a small Transformer language model on several GPUs (one process per GPU, torchrun)."""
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
    ap.add_argument("--async-sync", type=int, required=True, choices=[0, 1])
    ap.add_argument("--steps", type=int, default=20, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=3, help="gradient_accumulation_steps (micro-batches per step)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=600000, help="sync_chunk_numel (elements)")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient_clipping (0: off)")
    ap.add_argument("--untied", action="store_true", help="output projection with its own weight")
    ap.add_argument("--out", required=True, help="output directory for this run")
    args = ap.parse_args()


    torch.use_deterministic_algorithms(True)
    # deterministic kernels only; skip the extra fill of newly created tensors (it costs time)
    torch.utils.deterministic.fill_uninitialized_memory = False
    fleetrain.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    # Same initial weights on every rank; different data on every rank.
    model = TinyLM(tied=not args.untied)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    ft_config = {
        "micro_batch_per_device": args.batch,
        "gradient_accumulation_steps": args.accum,
        "report_every_steps": 10**9,
        "shard_allow_untested_optimizer": True,
        "gradient_clipping": args.clip,
        "shard_force_ft_cpu_optimizer": False,
        "shard_optimization": {
            "stage": 2,
            "async_grad_sync": bool(args.async_sync),
            "packed_grads": True,
            "sync_chunk_numel": args.chunk,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
        },
    }
    engine, _, _, _ = fleetrain.initialize(model=model, optimizer=optimizer, config=ft_config)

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
             f"batch={args.batch} lr={args.lr} shard_stage=2 async_grad_sync={bool(args.async_sync)} "
             f"packed_grads=True sync_chunk_numel={args.chunk} offload_optimizer=cpu "
             f"gradient_accumulation_steps={args.accum} gradient_clipping={args.clip}")


    for step in range(args.steps):
        losses = []
        for micro in range(args.accum):
            k = step * args.accum + micro
            loss = engine(xs[k], ys[k])
            engine.backward(loss)
            engine.step()  # steps the optimizer after the last micro-batch of the step only
            losses.append(loss)
        if rank == 0:
            norm = sum(p.detach().double().pow(2).sum().item() for p in model.parameters())**0.5
            emit(f"step {step:03d} | loss {sum(l.item() for l in losses) / len(losses):.9f} | weight_norm {norm:.9f}"
                 f" | grad_norm {float(engine.get_global_grad_norm()):.9f}")


    if rank == 0:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name, p in sorted(model.named_parameters()):
            emit(f"final {name} sha {tensor_digest(p)}")
        log.close()


if __name__ == "__main__":
    main()
