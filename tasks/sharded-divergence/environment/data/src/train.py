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
    ap.add_argument("--ahead", type=int, default=0, help="ondemand_prefetch_bucket_size (elements)")
    ap.add_argument("--keep", type=int, default=0, help="ondemand_max_reuse_distance (elements)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=600000, help="sync_chunk_numel (elements)")
    ap.add_argument("--keep-small", type=int, default=30000,
                    help="ondemand_param_persistence_threshold (elements): smaller parameters stay gathered")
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

    ft_config = {
        "micro_batch_per_device": args.batch,
        "gradient_accumulation_steps": 1,
        "report_every_steps": 10**9,
        "shard_allow_untested_optimizer": True,
        "shard_optimization": {
            "stage": 3,
            "async_grad_sync": True,
            "packed_grads": True,
            "sync_chunk_numel": args.chunk,
            "ondemand_prefetch_bucket_size": args.ahead,
            "ondemand_max_reuse_distance": args.keep,
            "ondemand_param_persistence_threshold": args.keep_small,
        },
    }
    # The parameters are split across the ranks as they are created (no rank ever holds the whole model).
    with fleetrain.shard.Init(config_dict_or_path=ft_config):
        model = TinyLM(init=False)
    # nn.MultiheadAttention reads the weights of its out_proj directly, not through out_proj's forward: fetch and
    # release all of an attention layer's parameters together
    fleetrain.utils.set_od_leaf_modules(model, [torch.nn.MultiheadAttention])
    # Same initial weights on every rank; different data on every rank.
    with fleetrain.shard.GatheredParameters(list(model.parameters()), modifier_rank=0):
        model.reset_parameters()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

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

        emit(f"config: world_size={world} model=TinyLM parameters={sum(p.ft_numel for p in model.parameters())} "
             f"batch={args.batch} lr={args.lr} shard_stage=3 prefetch_bucket_size={args.ahead} "
             f"max_reuse_distance={args.keep} sync_chunk_numel={args.chunk} "
             f"param_persistence_threshold={args.keep_small}")


    for step in range(args.steps):
        loss = engine(xs[step], ys[step])
        engine.backward(loss)
        engine.step()
        if rank == 0:
            emit(f"step {step:03d} | loss {loss.item():.9f}")


    import fleetrain as _ft
    with _ft.shard.GatheredParameters(list(model.parameters())):
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        digests = {name: tensor_digest(p) for name, p in sorted(model.named_parameters())}
    if rank == 0:
        torch.save(state, os.path.join(args.out, "final_weights.pt"))
        for name in sorted(digests):
            emit(f"final {name} sha {digests[name]}")
        log.close()


if __name__ == "__main__":
    main()
