#!/usr/bin/env bash
#SBATCH -J fg-seg-flow
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 00:45:00
#SBATCH -o out/seg-flow.%j.out
#SBATCH -e out/seg-flow.%j.out
# Submit from the repo root: sbatch scripts/run_seg_flow.sh
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME=/work/11808/shumera/ls6/flowgraph_shared_resources/hf_cache HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
PY="$ROOT/.venv/bin/python"
"$PY" "$ROOT/src/seg.py" && "$PY" "$ROOT/src/flow.py"
