#!/bin/bash
#SBATCH --job-name=recz3
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:55:00
#SBATCH --output=runs/z3a/slurm-%j.out

# Task 2 recording (ZeRO stage 3, gathered buffers kept and reused). Library copy: third_party/z3.
#   clean_plain                 installed library (same settings), for comparison only
#   bug_plain                   "run A" of the task (no recorder)
#   bug_traced                  "run B" of the task: the recording the agent gets
#   bug_validate                separate run with recorder AND weight/gradient dumps, only to check the gold method
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/z3a}
STEPS=${STEPS:-8}
PF=${PF:-300000}
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME LIB [extra args]
  name=$1; lib=$2; shift 2
  echo "=== $name (lib=$lib $*) ==="
  if [ "$lib" = bug ]; then export PYTHONPATH=$PWD/third_party/z3; else unset PYTHONPATH; fi
  $PY -c "import deepspeed; print('library:', deepspeed.__file__)" 2>&1 | grep library
  $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --prefetch "$PF" --reuse 0 --steps "$STEPS" \
      --out "$OUT/$name" "$@" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
}
RUNS=${RUNS:-"clean_plain bug_plain bug_traced bug_validate"}
for name in $RUNS; do
  case $name in
    clean_plain)  run clean_plain clean ;;
    bug_plain)    run bug_plain bug ;;
    bug_traced)   run bug_traced bug --trace ;;
    bug_validate) run bug_validate bug --trace --validate ;;
  esac
done
unset PYTHONPATH
echo "=== comparison against clean_plain ==="
$PY repro/compare.py $OUT/clean_plain $OUT/bug_plain $OUT/bug_traced $OUT/bug_validate 2>&1 | grep -v pynvml
for d in bug_traced bug_validate; do $PY tracer/join.py $OUT/$d/trace > $OUT/$d/join_report.txt 2>&1; echo "join $d exit $?"; done
ls -la $OUT/bug_traced/trace $OUT/bug_validate/validate
