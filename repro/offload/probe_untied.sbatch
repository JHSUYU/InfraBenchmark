#!/bin/bash
#SBATCH --job-name=offuntie
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00

# Does the upstream lifetime problem of an over-sized parameter's gradient (its gradient is not copied into the
# bucket buffer; the reference is dropped while the reduction stream may still read it) show up with the task 3
# model when its output projection has its own weight? Library: only the upstream fix of #5545. No recorder.
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/offuntie}
mkdir -p $OUT
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
export PYTHONPATH=$PWD/third_party/offload_fix
run() {  # name overlap
  echo "=== $1 (overlap=$2) ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/offload/train.py --overlap $2 --steps 6 --accum 3 \
      --untied --out $OUT/$1 > $OUT/$1.stdout 2>&1
  echo "exit code $?"
  grep -E "^step|Error|error|nan" $OUT/$1.stdout | head -8
}
run off_a 0
run on_a 1
run on_b 1
run on_c 1
unset PYTHONPATH
echo "=== comparison against off_a ==="
$PY repro/compare.py $OUT/off_a $OUT/on_a $OUT/on_b $OUT/on_c 2>&1 | grep -v pynvml
