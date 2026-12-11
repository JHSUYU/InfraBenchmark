#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --partition=gpu
#SBATCH --constraint=rtx_2080ti
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=runs/probe/slurm-%j.out
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python repro/probe/${PROBE:-alloc_reuse.py} 2>&1 | grep -v pynvml
