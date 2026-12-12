#!/bin/bash
#SBATCH -p gpu
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
# Harbor-like oracle run without docker: the task image (python:3.11-slim + data in /app, as the Dockerfiles say)
# under apptainer; /solution/solve.sh, then /tests/test.sh; reward.txt must be 1. Not Harbor itself.
set -u
ROOT=/u/vnr3ne/InfraBenchmark
W=$ROOT/build_dev/harness_emul
module load apptainer/1.3.6
export APPTAINER_CACHEDIR=$ROOT/.cache/apptainer APPTAINER_TMPDIR=$ROOT/.cache/apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$W"
hostname; apptainer --version
[ -f "$W/py311.sif" ] || apptainer pull "$W/py311.sif" docker://python:3.11-slim || { echo PULL FAILED; exit 1; }
for t in silent-divergence sharded-divergence offload-divergence; do
  R=$W/$t; rm -rf "${R:?}"; mkdir -p "$R/logs"
  cp -r "$ROOT/tasks/$t/environment/data" "$R/app"
  cp -r "$ROOT/tasks/$t/tests" "$R/tests"; cp -r "$ROOT/tasks/$t/solution" "$R/solution"
  s=$(date +%s)
  apptainer exec --containall --no-home --pwd /app \
    --bind "$R/app:/app,$R/tests:/tests,$R/solution:/solution,$R/logs:/logs" "$W/py311.sif" \
    bash -c 'python3 --version; timeout 3600 bash /solution/solve.sh > /logs/solve.txt 2>&1; echo solve_exit $?; timeout 120 bash /tests/test.sh > /logs/test.txt 2>&1; echo test_exit $?'
  e=$(date +%s)
  echo "$t: seconds $((e - s)) reward $(cat "$R/logs/verifier/reward.txt" 2>/dev/null || echo none)"
  # the empty answer must get reward 0
  rm -f "$R/app/answer.json" "$R/logs/verifier/reward.txt"
  apptainer exec --containall --no-home --pwd /app \
    --bind "$R/app:/app,$R/tests:/tests,$R/logs:/logs" "$W/py311.sif" bash -c 'bash /tests/test.sh > /dev/null 2>&1'
  echo "$t: no answer -> reward $(cat "$R/logs/verifier/reward.txt" 2>/dev/null || echo none)"
done
