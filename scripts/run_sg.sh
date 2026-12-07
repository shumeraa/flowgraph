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
# Final-project scene graph (src/sg_pipeline.py). Usage: sbatch scripts/run_sg.sh [scene] [mode]
#   scene: default scene0318_00 (the scene of Aaron's report)
#   mode : full (default) | ablations (no-m1, no-m2, no-m3, baseline in one job) | no-m1 | no-m2 | no-m3 | baseline (one run each)
# Run the full pipeline first; start the ablations after it, so they share its VLM cache:
#   sbatch scripts/run_sg.sh scene0318_00                      -> prints a job id
#   sbatch --dependency=afterok:<job id> scripts/run_sg.sh scene0318_00 ablations
# If the ablations job hits the 2 h limit, submit the four modes as separate jobs, each chained to the previous one
# (sbatch --dependency=afterany:<previous job id> ...), so no two jobs write the shared cache at the same time.
# Same vLLM server as run_graph.sh, but with up to 6 images per prompt (M1 sends 2, M2 up to 5).
# Only detection calls are shared between variants from the cache (relation and M1/M2 prompts contain object IDs, which differ).
# "Unsure" re-identifications go to out/sg/<scene>/<variant>/review_queue.json (batch jobs cannot ask); see docs/sg_pipeline.md.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; SCENE=${1:-scene0318_00}; MODE=${2:-full}
case "$MODE" in
  full) RUNS=("") ;;
  no-m1) RUNS=("--no-m1") ;;
  no-m2) RUNS=("--no-m2") ;;
  no-m3) RUNS=("--no-m3") ;;
  baseline) RUNS=("--no-m1 --no-m2 --no-m3") ;;
  ablations) RUNS=("--no-m1" "--no-m2" "--no-m3" "--no-m1 --no-m2 --no-m3") ;;
  *) echo "unknown mode: $MODE"; exit 1 ;;
esac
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
for V in "${RUNS[@]}"; do $PY sg_pipeline.py "$SCENE" --human queue $V; done        # $V unquoted on purpose: "--no-m1 --no-m2" = 2 flags
kill $SRVPID
