#!/bin/bash
#SBATCH --job-name=z3diag
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=runs/z3probe/diag-%j.out
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_HOME=$PWD/third_party/cuda_nvcc PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
export PYTHONPATH=$PWD/third_party/z3
for pf in ${PFS:-0 300000 600000}; do
  echo "=== pool prefetch=$pf diag ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --steps 3 --prefetch $pf --reuse 0 --diag \
      --out runs/z3probe/diag_pf$pf > runs/z3probe/diag_pf$pf.stdout 2>&1
  echo "exit $?"; grep -E "DIAG|Error" runs/z3probe/diag_pf$pf.stdout | head -12
done
