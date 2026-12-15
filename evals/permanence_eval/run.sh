#!/usr/bin/env bash
#SBATCH -J permanence-eval
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=32
#SBATCH -o evals/permanence_eval/out/logs/run.%j.out
#SBATCH -e evals/permanence_eval/out/logs/run.%j.out
# Predictions for all arms on the 20 dev + 50 eval scenes (perm.py), then scoring (perm_score.py) once every scene is done.
# Resumable and safe to run as several jobs at once. Usage, from the repo root: sbatch evals/permanence_eval/run.sh
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources}; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; E="$ROOT/evals/permanence_eval"; NW=${NW:-6}; cd "$E"
export VSE_THREADS=${VSE_THREADS:-8} HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY perm.py status && { $PY perm_score.py; exit; }
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$E" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > out/logs/vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 360); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 10; done
echo "server up after $((i*10)) s"
W=(); for k in $(seq 1 $NW); do CUDA_VISIBLE_DEVICES=2 $PY perm.py work > out/logs/work.$SLURM_JOB_ID.$k.log 2>&1 & W+=($!); done
wait "${W[@]}"; kill $SRVPID
$PY perm.py status && $PY perm_score.py
