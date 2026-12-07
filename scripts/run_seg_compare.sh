#!/usr/bin/env bash
#SBATCH -J fg-segcmp
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/segcmp.%j.out
#SBATCH -e out/segcmp.%j.out
# Dev split only. Needs scripts/run_extract_frames.sh done. Submit from the repo root.
# 1 SAM-auto + DINO baseline (.venv)  2 all VLM calls (vLLM container)  3 SAM on VLM boxes, DINO+SAM on VLM vocab (.venv)
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; mkdir -p ../out/seg_cmp
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
PY="$ROOT/.venv/bin/python"
"$PY" sn_stage1.py || exit 1
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache \
       APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" python3 sn_vlm.py || exit 1
"$PY" sn_stage3.py
