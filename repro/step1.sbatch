#!/bin/bash
#SBATCH --job-name=ds5545-step1
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=runs/step1/slurm-%j.out

# Step 1: real-GPU reproduction. Overlap off (twice, to check the baseline is
# deterministic) versus overlap on with deepspeed 0.14.2 (three times, because
# a race may give a different result each time).
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# deepspeed 0.14.2 runs "nvcc -V" at import time on GPU machines; this is only for that check.
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
# keep DeepSpeed caches inside this directory
export TRITON_CACHE_DIR=$PWD/.cache/triton
OUT=runs/step1

echo "host class: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
$PY -c "import torch, deepspeed; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'deepspeed', deepspeed.__version__, 'gpus', torch.cuda.device_count())"

run() {  # run NAME OVERLAP
  echo "=== $1 (overlap_comm=$2) ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/train.py --overlap "$2" --out "$OUT/$1" \
      > "$OUT/$1.stdout" 2>&1
  echo "exit code $?"
}

run off_a 0
run off_b 0
run buggy_a 1
run buggy_b 1
run buggy_c 1

echo "=== comparison against off_a ==="
$PY repro/compare.py $OUT/off_a $OUT/off_b $OUT/buggy_a $OUT/buggy_b $OUT/buggy_c
