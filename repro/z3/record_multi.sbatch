#!/bin/bash
#SBATCH --job-name=recz3m
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:55:00
# Task 2 recording on TWO nodes with different cards (2 processes per node, NCCL between the nodes over the
# network). Pick the nodes with --nodelist. Same runs as record.sbatch:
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
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=${OUT:-runs/z3t}
STEPS=${STEPS:-8}
PF=${PF:-300000}
BUCKET=${BUCKET:-600000}
TRAIN=${TRAIN:-repro/z3/train.py}
mkdir -p "$OUT"
srun bash -c 'echo "node $SLURM_NODEID $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | sort | uniq -c | tr -s " ")"'
PORT=29700
run() {  # run NAME LIB [extra args]
  name=$1; lib=$2; shift 2
  echo "=== $name (lib=$lib $*) ==="
  if [ "$lib" = bug ]; then PP=$PWD/third_party/z3; else PP=; fi
  PORT=$((PORT + 1))
  PYTHONPATH=$PP $PY -c "import deepspeed; print('library:', deepspeed.__file__)" 2>&1 | grep library
  srun --export=ALL,PYTHONPATH=$PP bash -c "$PY -m torch.distributed.run --nnodes=2 --node_rank=\$SLURM_NODEID \
      --nproc_per_node=2 --master_addr=$MASTER_ADDR --master_port=$PORT $TRAIN --prefetch $PF --bucket $BUCKET --reuse 0 \
      --steps $STEPS --out $OUT/$name $* > $OUT/$name.node\$SLURM_NODEID.stdout 2>&1; echo node \$SLURM_NODEID exit code \$?"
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
echo "=== comparison against clean_plain ==="
$PY repro/compare.py $OUT/clean_plain $OUT/bug_plain $OUT/bug_traced $OUT/bug_validate 2>&1 | grep -v pynvml
for d in bug_traced bug_validate; do $PY tracer/join.py $OUT/$d/trace > $OUT/$d/join_report.txt 2>&1; echo "join $d exit $?"; done
ls -la $OUT/bug_traced/trace $OUT/bug_validate/validate
