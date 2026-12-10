#!/bin/bash
#SBATCH --job-name=ds5545-step2
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=runs/step2/slurm-%j.out

# Step 2: record real GPU traces (all 4 ranks, several training steps) for
# overlap off and for overlap on with deepspeed 0.14.2. Also run both
# configurations untraced with the same number of steps, so we can see whether
# recording changes the outcome.
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# deepspeed 0.14.2 runs "nvcc -V" at import time on GPU machines; this is only for that check.
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
# keep DeepSpeed caches inside this directory
export TRITON_CACHE_DIR=$PWD/.cache/triton
OUT=runs/step2
STEPS=${STEPS:-6}

echo "host class: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"

run() {  # run NAME OVERLAP [extra args]
  name=$1; overlap=$2; shift 2
  echo "=== $name (overlap_comm=$overlap $*) ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/train.py --overlap "$overlap" --steps "$STEPS" \
      --out "$OUT/$name" "$@" > "$OUT/$name.stdout" 2>&1
  echo "exit code $?"
}

run off_plain 0
run buggy_plain 1
run off_traced 0 --trace
run buggy_traced 1 --trace

echo "=== comparison against off_plain ==="
$PY repro/compare.py $OUT/off_plain $OUT/buggy_plain $OUT/off_traced $OUT/buggy_traced 2>&1 | grep -v "pynvml"
ls -la $OUT/off_traced/trace $OUT/buggy_traced/trace

# Learning-rate sweep (untraced): look for a setting where the wrong result is
# easy to see in the loss, not only in the weights.
for lr in 0.5 2 8; do
  STEPS=40 run "sweep_lr${lr}_off" 0 --lr $lr
  STEPS=40 run "sweep_lr${lr}_buggy" 1 --lr $lr
  echo "lr=$lr  off: $(tail -n 13 $OUT/sweep_lr${lr}_off/train.log | head -1 | cut -c1-32)   buggy: $(tail -n 13 $OUT/sweep_lr${lr}_buggy/train.log | head -1 | cut -c1-32)"
done
