#!/bin/bash
#SBATCH --job-name=recoffm
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:50:00
# Task 3 recording on TWO nodes with different cards (2 processes per node, NCCL between the nodes over the
# network). Pick the nodes with --nodelist. BUGLIB: library copy with the bug (default third_party/offload_v5);
# EXTRA: more train.py options for every run (e.g. --clip 0.85). Same runs as record.sbatch:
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
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=${OUT:-runs/off7}
STEPS=${STEPS:-6}
ACCUM=${ACCUM:-3}
mkdir -p "$OUT"
srun bash -c 'echo "node $SLURM_NODEID $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | sort | uniq -c | tr -s " ")"'
PORT=29600
run() {  # run NAME LIB OVERLAP [extra args]
  name=$1; lib=$2; ov=$3; shift 3
  echo "=== $name (lib=$lib overlap=$ov $*) ==="
  if [ "$lib" = bug ]; then PP=$PWD/${BUGLIB:-third_party/offload_v5}; else PP=; fi
  PORT=$((PORT + 1))
  PYTHONPATH=$PP $PY -c "import deepspeed; print('library:', deepspeed.__file__)" 2>&1 | grep library
  srun --export=ALL,PYTHONPATH=$PP bash -c "$PY -m torch.distributed.run --nnodes=2 --node_rank=\$SLURM_NODEID \
      --nproc_per_node=2 --master_addr=$MASTER_ADDR --master_port=$PORT repro/offload/train.py --overlap $ov \
      --steps $STEPS --accum $ACCUM --out $OUT/$name ${EXTRA:-} $* > $OUT/$name.node\$SLURM_NODEID.stdout 2>&1; \
      echo node \$SLURM_NODEID exit code \$?"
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
echo "=== comparison against off_plain ==="
$PY repro/compare.py $OUT/off_plain $OUT/bug_plain $OUT/off_traced $OUT/bug_traced $OUT/bug_validate 2>&1 | grep -v pynvml
ls -la $OUT/bug_traced/trace $OUT/bug_validate/validate
