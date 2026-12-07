#!/usr/bin/env bash
#SBATCH -J fg-track
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH -o out/track.%j.out
#SBATCH -e out/track.%j.out
# WAFT warp-tracking test on the dev GT masks. Needs scripts/run_extract_frames.sh done. Submit from the repo root.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
"$ROOT/.venv/bin/python" -u sn_track.py
