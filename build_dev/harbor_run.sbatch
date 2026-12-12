#!/bin/bash
#SBATCH -p gpu
#SBATCH -t 00:50:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
# Real Harbor (0.28, its singularity backend, under apptainer) on the three tasks: agent "oracle" (runs
# solution/solve.sh) and agent "nop" (does nothing). The backend needs a ready image, so per task an image is built
# from python:3.11-slim with environment/data copied to /app (what the Dockerfile does), and a run copy of the task
# gets docker_image = that image. Telemetry off; HOME in the project.
set -u
ROOT=/u/vnr3ne/InfraBenchmark
W=$ROOT/build_dev/harbor_run
HB=$ROOT/build_dev/harbor_pkg/venv/bin/harbor
module load apptainer/1.3.6
export APPTAINER_CACHEDIR=$ROOT/.cache/apptainer APPTAINER_TMPDIR=$ROOT/.cache/apptainer_tmp
export HARBOR_TELEMETRY=0 HOME=$W/home XDG_CACHE_HOME=$W/home/.cache XDG_CONFIG_HOME=$W/home/.config XDG_DATA_HOME=$W/home/.local/share
mkdir -p "$W/bin" "$W/sif" "$W/tasks" "$W/trials" "$HOME" "$APPTAINER_TMPDIR"
command -v singularity >/dev/null || { printf '#!/bin/bash\nexec apptainer "$@"\n' > "$W/bin/singularity"; chmod +x "$W/bin/singularity"; export PATH=$W/bin:$PATH; }
hostname; singularity --version; $HB --version
BASE=$ROOT/build_dev/harness_emul/py311.sif
[ -f "$BASE" ] || apptainer pull "$BASE" docker://python:3.11-slim
for t in silent-divergence sharded-divergence offload-divergence; do
  printf 'Bootstrap: localimage\nFrom: %s\n\n%%files\n    %s /app\n' "$BASE" "$ROOT/tasks/$t/environment/data" > "$W/sif/$t.def"
  rm -f "$W/sif/$t.sif"
  apptainer build "$W/sif/$t.sif" "$W/sif/$t.def" > "$W/sif/$t.build.log" 2>&1 || { echo "$t: IMAGE BUILD FAILED"; tail -5 "$W/sif/$t.build.log"; continue; }
  apptainer exec "$W/sif/$t.sif" ls /app | tr '\n' ' '; echo
  R=$W/tasks/$t; rm -rf "${R:?}"; cp -r "$ROOT/tasks/$t" "$R"
  python3 - "$R/task.toml" "$W/sif/$t.sif" <<'PY'
import sys
p, sif = sys.argv[1], sys.argv[2]
s = open(p).read()
assert s.count("[environment]\n") == 1 and "docker_image" not in s
open(p, "w").write(s.replace("[environment]\n", f'[environment]\ndocker_image = "{sif}"\n'))
PY
  for a in oracle nop; do
    rm -rf "${W:?}/trials/${t}_$a"
    s=$(date +%s)
    timeout 1200 $HB trials start -p "$R" -a $a -e singularity --environment-kwarg singularity_image_cache_dir=$W/sif \
      --trials-dir "$W/trials" --trial-name "${t}_$a" > "$W/trials/${t}_$a.log" 2>&1
    echo "$t $a: exit $? seconds $(( $(date +%s) - s ))"
    grep -h -o '"reward[^}]*' "$W/trials/${t}_$a/result.json" 2>/dev/null | head -2
    cat "$W/trials/${t}_$a/verifier/reward.txt" 2>/dev/null
    tail -3 "$W/trials/${t}_$a.log"
  done
done
