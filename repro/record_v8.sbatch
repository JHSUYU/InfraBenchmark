#!/bin/bash
#SBATCH --job-name=rec8
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=runs/v8/slurm-%j.out

# Eighth recording (task version 8): the library copy with the injected bug (repro/make_patched.py), 8 steps.
#   off_plain / off_traced      baseline, without and with the recorder
#   buggy_plain                 "run A" of the task (no recorder)
#   buggy_traced                "run B" of the task: the recording the agent gets
#   buggy_validate              separate run with recorder AND gradient dumps,
#                               used only to check the gold method against real numbers
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
# the library copy with the injected bug comes first on the import path
export PYTHONPATH=$PWD/third_party/injected_v8${PYTHONPATH:+:$PYTHONPATH}
$PY -c "import deepspeed; print('library:', deepspeed.__file__)" 2>&1 | grep library
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# deepspeed 0.14.2 runs "nvcc -V" at import time on GPU machines; this is only for that check.
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
# keep DeepSpeed caches inside this directory
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/v8}
STEPS=${STEPS:-8}
LR=${LR:-0.5}
BUCKET=${BUCKET:-600000}  # reduce_bucket_size (elements)

echo "host class: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME OVERLAP [extra args]
  name=$1; overlap=$2; shift 2
  echo "=== $name (overlap_comm=$overlap $*) ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/train.py --overlap "$overlap" --steps "$STEPS" --lr "$LR" \
      --bucket "$BUCKET" --out "$OUT/$name" "$@" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
}

RUNS=${RUNS:-"off_plain buggy_plain off_traced buggy_traced buggy_validate"}
for name in $RUNS; do
  case $name in
    off_plain)      run off_plain 0 ;;
    buggy_plain)    run buggy_plain 1 ;;
    off_traced)     run off_traced 0 --trace ;;
    buggy_traced)   run buggy_traced 1 --trace ;;
    buggy_validate) run buggy_validate 1 --trace --validate ;;
  esac
done

echo "=== comparison against off_plain ==="
$PY repro/compare.py $OUT/off_plain $OUT/buggy_plain $OUT/off_traced $OUT/buggy_traced $OUT/buggy_validate 2>&1 | grep -v "pynvml"
ls -la $OUT/off_traced/trace $OUT/buggy_traced/trace $OUT/buggy_validate/trace $OUT/buggy_validate/validate
