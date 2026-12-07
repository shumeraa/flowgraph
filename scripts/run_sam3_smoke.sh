#!/usr/bin/env bash
#SBATCH -J fg-sam3smoke
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 00:30:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/sam3smoke.%j.out
#SBATCH -e out/sam3smoke.%j.out
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
"$ROOT/.venv/bin/python" -u sn_sam3.py stage1 3
