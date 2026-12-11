#!/bin/bash
#SBATCH --job-name=recoff
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=runs/off1/slurm-%j.out

# Task 3 recording (ZeRO-2, optimizer on the CPU, gradient accumulation). Library copy: third_party/offload.
#   off_plain / off_traced      baseline (installed library, overlap_comm off), without and with the recorder
#   bug_plain                   "run A" of the task (no recorder)
#   bug_traced                  "run B" of the task: the recording the agent gets
#   bug_validate                separate run with recorder AND gradient dumps, only to check the gold method
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/off1}
STEPS=${STEPS:-6}
ACCUM=${ACCUM:-3}
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME LIB OVERLAP [extra args]
  name=$1; lib=$2; ov=$3; shift 3
  echo "=== $name (lib=$lib overlap=$ov $*) ==="
  if [ "$lib" = bug ]; then export PYTHONPATH=$PWD/third_party/offload; else unset PYTHONPATH; fi
  $PY -c "import deepspeed; print('library:', deepspeed.__file__)" 2>&1 | grep library
  $PY -m torch.distributed.run --nproc_per_node=4 repro/offload/train.py --overlap "$ov" --steps "$STEPS" \
      --accum "$ACCUM" --out "$OUT/$name" "$@" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
}
RUNS=${RUNS:-"off_plain bug_plain off_traced bug_traced bug_validate"}
for name in $RUNS; do
  case $name in
    off_plain)    run off_plain off 0 ;;
    bug_plain)    run bug_plain bug 1 ;;
    off_traced)   run off_traced off 0 --trace ;;
    bug_traced)   run bug_traced bug 1 --trace ;;
    bug_validate) run bug_validate bug 1 --trace --validate ;;
  esac
done
unset PYTHONPATH
echo "=== comparison against off_plain ==="
$PY repro/compare.py $OUT/off_plain $OUT/bug_plain $OUT/off_traced $OUT/bug_traced $OUT/bug_validate 2>&1 | grep -v pynvml
ls -la $OUT/bug_traced/trace $OUT/bug_validate/validate
