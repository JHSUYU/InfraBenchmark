#!/bin/bash
#SBATCH --job-name=offclip
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:30:00

# How large are the global gradient norms of the task 3 model (library with only the upstream fix of #5545,
# overlap_comm on)? Runs with clipping off and on. No recorder.
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=$PWD/third_party/cuda_nvcc
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
OUT=${OUT:-runs/offclip}
mkdir -p $OUT
echo "host: $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
export PYTHONPATH=$PWD/third_party/offload_fix
for clip in 0 1.0; do
  echo "=== fix clip=$clip ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/offload/train.py --overlap 1 --steps 6 --accum 3 \
      --clip $clip --out $OUT/fix_clip$clip > $OUT/fix_clip$clip.stdout 2>&1
  echo "exit code $?"
  grep -E "^step|Error|error|nan" $OUT/fix_clip$clip.stdout | head -12
done
