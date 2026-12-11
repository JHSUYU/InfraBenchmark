#!/bin/bash
#SBATCH --job-name=z3probe
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=runs/z3probe/slurm-%j.out

# Task 2 feasibility probe (ZeRO-3). No recorder. clean = installed library, pool = third_party/z3 copy.
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/z3probe}
STEPS=${STEPS:-8}
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME LIBRARY PREFETCH
  name=$1; lib=$2; pf=$3
  echo "=== $name (lib=$lib prefetch=$pf) ==="
  if [ "$lib" = pool ]; then export PYTHONPATH=$PWD/third_party/z3; else unset PYTHONPATH; fi
  $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --steps "$STEPS" --prefetch "$pf" --reuse 0 \
      --out "$OUT/$name" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
  grep -E "^step|Error|error|nan" "$OUT/$name.stdout" | head -12
}
run clean_a clean 0
run clean_b clean 0
run pool_a pool 0
run pool_b pool 0
run clean_pf clean 300000
run pool_pf_a pool 300000
run pool_pf_b pool 300000
unset PYTHONPATH
echo "=== comparison against clean_a ==="
$PY repro/compare.py $OUT/clean_a $OUT/clean_b $OUT/pool_a $OUT/pool_b $OUT/clean_pf $OUT/pool_pf_a $OUT/pool_pf_b 2>&1 | grep -v pynvml
