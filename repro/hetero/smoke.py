"""Multi-node smoke test: which card each rank has, NCCL all-reduce times across the nodes."""
import os
import socket
import time

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
name = torch.cuda.get_device_name(local)
x = torch.randn(256 * 1024, device="cuda")  # 1 MiB
a = torch.randn(2048, 2048, device="cuda")
for _ in range(3):
    dist.all_reduce(x)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    dist.all_reduce(x)
torch.cuda.synchronize()
ar = (time.time() - t0) / 20 * 1e6
t0 = time.time()
for _ in range(20):
    a @ a
torch.cuda.synchronize()
mm = (time.time() - t0) / 20 * 1e6
info = [None] * world
dist.all_gather_object(info, (rank, socket.gethostname(), name, round(ar), round(mm)))
if rank == 0:
    for r in info:
        print("rank %d host %s card %s  allreduce_1MiB_us %d  matmul_2048_us %d" % r)
dist.destroy_process_group()
