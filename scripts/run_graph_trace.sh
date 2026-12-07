#!/usr/bin/env bash
#SBATCH -J fg-trace
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 00:30:00
#SBATCH -o out/graph_trace.%j.out
#SBATCH -e out/graph_trace.%j.out
# Debug: per-frame track/GT trace for the scene graph (uses cached VLM boxes; no VLM server). Usage: sbatch scripts/run_graph_trace.sh [scene]
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; SCENE=${1:-scene0318_00}
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 SAM3=1 TRACE=1
"$ROOT/.venv/bin/python" sn_graph.py "$SCENE" flow
