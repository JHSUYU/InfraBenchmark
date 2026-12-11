#!/bin/bash
#SBATCH --job-name=hetsmoke
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
# usage: sbatch --constraint="[A*1&B*1]" --output=... repro/hetero/smoke.sbatch
set -u
cd "$SLURM_SUBMIT_DIR"
export CUDA_HOME=$PWD/third_party/cuda_nvcc TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
echo "nodes: $SLURM_JOB_NODELIST master $MASTER_ADDR"
srun bash -c 'echo "$(hostname) node $SLURM_NODEID $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | tr -s " ")"; \
  '$PWD'/.venv/bin/python -m torch.distributed.run --nnodes=2 --node_rank=$SLURM_NODEID --nproc_per_node=2 \
  --master_addr=$MASTER_ADDR --master_port=29533 repro/hetero/smoke.py' 2>&1 | grep -v "pynvml\|import pynvml" | grep -v "^\s*$" | grep -iv "NCCL INFO cudaDriverVersion\|Bootstrap\|comm 0x" | tail -40
