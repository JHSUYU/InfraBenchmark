#!/bin/bash
#SBATCH --job-name=z3sweep
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=runs/z3probe/sweep-%j.out
# Task 2: which prefetch sizes make backward read changed weights (LIFO pool), and does it change the result.
set -u
cd "$SLURM_SUBMIT_DIR"
PY=$PWD/.venv/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_HOME=$PWD/third_party/cuda_nvcc PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=$PWD/.cache/triton TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions
export PYTHONPATH=$PWD/third_party/z3
for pf in ${PFS:-100000 200000 262144 300000 400000 500000}; do
  echo "=== pool prefetch=$pf ==="
  $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --steps 3 --prefetch $pf --reuse 0 --diag \
      --out runs/z3probe/sw_pf$pf > runs/z3probe/sw_pf$pf.stdout 2>&1
  echo "exit $?"
  grep "^DIAG" runs/z3probe/sw_pf$pf.stdout | $PY -c "
import sys,re
for l in sys.stdin:
    m=re.match(r'DIAG rank (\d) step (\d) (.*)',l); d=eval(m.group(3))
    print('rank',m.group(1),'step',m.group(2),{k:v for k,v in d.items() if 'changed' in k})"
done
for pf in ${FULL:-300000}; do
  for x in a b; do
    $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --steps 8 --prefetch $pf --reuse 0 \
        --out runs/z3probe/full_pf${pf}_$x > runs/z3probe/full_pf${pf}_$x.stdout 2>&1
    echo "full pf=$pf $x exit $?"
  done
  unset PYTHONPATH
  $PY -m torch.distributed.run --nproc_per_node=4 repro/z3/train.py --steps 8 --prefetch $pf --reuse 0 \
      --out runs/z3probe/clean_pf${pf} > runs/z3probe/clean_pf${pf}.stdout 2>&1
  $PY repro/compare.py runs/z3probe/clean_pf${pf} runs/z3probe/full_pf${pf}_a runs/z3probe/full_pf${pf}_b 2>&1 | grep -v pynvml
  export PYTHONPATH=$PWD/third_party/z3
done
