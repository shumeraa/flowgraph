#!/usr/bin/env bash
#SBATCH -J fg-walk30
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 08:00:00
#SBATCH --cpus-per-task=32
#SBATCH -o out/walk30/run.%j.out
#SBATCH -e out/walk30/run.%j.out
# Compact walkthroughs, base + M1 + M2 (src/sg_walk30.py). Finished scenes are skipped, so resubmitting continues.
# Usage: mkdir -p out/walk30 && sbatch scripts/run_walk30.sh <scene> [<scene> ...]      (FLAGS=--base: M1 and M2 off -> walkthroughs/base/)
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources}; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; SCENES="${*:?give scenes}"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > ../out/walk30/vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"
export CUDA_VISIBLE_DEVICES=2
printf '%s\n' $SCENES | xargs -P 2 -I{} $PY sg_walk30.py run {} ${FLAGS:-}; RC=$?                         # 2 scenes at a time (4 ran one 40 GB GPU out of memory)
echo "=== done $(date +%T), exit $RC"; kill $SRVPID; exit $RC
