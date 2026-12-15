#!/usr/bin/env bash
#SBATCH -J fg-review
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 08:00:00
#SBATCH --cpus-per-task=32
#SBATCH -o out/review/run.%j.out
#SBATCH -e out/review/run.%j.out
# Human review dataset, step 1: baseline + M1/M2/M3 cases on every dev scene (src/rv_run.py). Finished scenes are skipped, so resubmitting continues.
# Usage: mkdir -p out/review && sbatch scripts/run_review.sh [<scene> ...]      then: python src/rv_build.py
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources}; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; SCENES="${*:-$(cat "$ROOT/splits/dev.txt")}"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > ../out/review/vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"
export CUDA_VISIBLE_DEVICES=2
$PY rv_run.py scene0318_00 || { echo 'test scene failed'; kill $SRVPID; exit 1; }                # shortest scene first: stop early if something is broken
printf '%s\n' $SCENES | xargs -P 2 -I{} $PY rv_run.py {}                                      # 4 at once ran one 40 GB GPU out of memory
echo "=== done $(date +%T): $(ls ../out/review/runs/*/m2.pkl | wc -l) scenes"; kill $SRVPID
