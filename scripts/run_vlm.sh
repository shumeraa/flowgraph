#!/usr/bin/env bash
#SBATCH -J fg-vlm
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 00:30:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/vlm.%j.out
#SBATCH -e out/vlm.%j.out
# Needs out/seg from run_seg_flow.sh. Submit from the repo root: sbatch scripts/run_vlm.sh
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache \
       APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" python3 vlm.py
