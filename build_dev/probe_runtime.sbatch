#!/bin/bash
#SBATCH -p gpu
#SBATCH -t 00:05:00
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
hostname
for c in apptainer singularity docker podman enroot ch-run udocker; do printf "%s: " $c; command -v $c || echo none; done
ls /usr/bin | grep -i -E "apptainer|singularity|podman|docker|enroot" || true
(module avail 2>&1 | grep -i -E "apptainer|singularity|container" | head) || true
