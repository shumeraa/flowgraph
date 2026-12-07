#!/bin/bash
#SBATCH -A CCR25016
#SBATCH -p development
#SBATCH -N 1 -n 1 -t 01:00:00
#SBATCH -J extract
#SBATCH -o /work/11808/shumera/ls6/projects/flowgraph/out/slurm_%x_%j.out
# dev split only (eval is untouched until final numbers)
cd /work/11808/shumera/ls6/projects/flowgraph && .venv/bin/python -I scripts/extract_frames.py splits/dev.txt 0.5
