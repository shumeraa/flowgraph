#!/usr/bin/env bash
#SBATCH -J fg-sg
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/sg.%j.out
#SBATCH -e out/sg.%j.out
# Final-project scene graph (src/sg_pipeline.py): full pipeline, then one run per modification switched off.
# Usage: sbatch scripts/run_sg.sh [scene] (default scene0318_00, the scene of the report).
# Same vLLM server as run_graph.sh, but with up to 6 images per prompt (M1 sends 2, M2 up to 5).
# VLM answers are cached in out/sg/<scene>/vlm_cache.json, so the ablations mostly reuse the full run's calls.
# "Unsure" re-identifications go to out/sg/<scene>/<variant>/review_queue.json (batch jobs cannot ask); see docs/sg_pipeline.md.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; SCENE=${1:-scene0318_00}
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG"; nvidia-smi -L
if [ "$NG" -ge 3 ]; then SRV=0,1; CLI=2; UTIL=0.90; else SRV=0,1; CLI=1; UTIL=0.70; fi
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=$SRV apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization $UTIL --limit-mm-per-prompt '{"image":6}' --port 8000 > ../out/sg_vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
for i in $(seq 1 240); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"
export CUDA_VISIBLE_DEVICES=$CLI
PY="$ROOT/.venv/bin/python"
$PY sg_pipeline.py "$SCENE" --human queue
for V in --no-m1 --no-m2 --no-m3 "--no-m1 --no-m2 --no-m3"; do $PY sg_pipeline.py "$SCENE" --human queue $V; done
kill $SRVPID
