#!/bin/bash
#SBATCH -A CCR25016
#SBATCH -p normal
#SBATCH -N 1 -n 1 -t 01:00:00
#SBATCH -J extract_sl
#SBATCH -o /work/11808/shumera/ls6/projects/flowgraph/out/slurm_%x_%j.out
# Parallel helper for run_extract_frames.sh. Usage: sbatch scripts/run_extract_frames_slice.sh a:b  (slice of the dev split)
cd /work/11808/shumera/ls6/projects/flowgraph && .venv/bin/python -I scripts/extract_frames.py splits/dev.txt 0.5 "$1"
