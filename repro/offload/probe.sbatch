#!/bin/bash
#SBATCH --job-name=offprobe
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=runs/offprobe/slurm-%j.out

# Task 3 feasibility probe (ZeRO-2, CPU offload, gradient accumulation). No recorder.
#   off   = installed library, overlap_comm off
#   fix   = third_party/offload_fix (only the upstream fix of #5545), overlap_comm on
#   bug   = third_party/offload (injected bug), overlap_comm on
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/offprobe}
STEPS=${STEPS:-6}
ACCUM=${ACCUM:-3}
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME LIB OVERLAP
  name=$1; lib=$2; ov=$3
  echo "=== $name (lib=$lib overlap=$ov) ==="
  case $lib in
    off) unset PYTHONPATH ;;
    fix) export PYTHONPATH=$PWD/third_party/offload_fix ;;
    bug) export PYTHONPATH=$PWD/third_party/offload ;;
  esac
  $PY -m torch.distributed.run --nproc_per_node=4 repro/offload/train.py --overlap "$ov" --steps "$STEPS" \
      --accum "$ACCUM" --out "$OUT/$name" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
  grep -E "^step|Error|error|nan" "$OUT/$name.stdout" | head -12
}
run off_a off 0
run off_b off 0
run fix_a fix 1
run fix_b fix 1
run bug_a bug 1
run bug_b bug 1
unset PYTHONPATH
echo "=== comparison against off_a ==="
$PY repro/compare.py $OUT/off_a $OUT/off_b $OUT/fix_a $OUT/fix_b $OUT/bug_a $OUT/bug_b 2>&1 | grep -v pynvml
