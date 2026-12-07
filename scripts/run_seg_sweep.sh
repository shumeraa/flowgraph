#!/usr/bin/env bash
#SBATCH -J fg-seg-sweep
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 01:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/seg-sweep.%j.out
#SBATCH -e out/seg-sweep.%j.out
# Compare detector vocabularies (fixed / wide / VLM-proposed). Submit from the repo root.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
PY="$ROOT/.venv/bin/python"
"$PY" "$ROOT/src/seg.py" --vocab fixed && "$PY" "$ROOT/src/seg.py" --vocab wide || exit 1
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache \
       APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" python3 vlm_vocab.py || exit 1
"$PY" "$ROOT/src/seg.py" --vocab vlm
