#!/usr/bin/env bash
#SBATCH -J fg-graph
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/graph.%j.out
#SBATCH -e out/graph.%j.out
# Stretch goal: text scene graph of one small dev scene. Usage: sbatch scripts/run_graph.sh [scene] (default scene0318_00; SAM3=1 in the environment -> SAM 3 masks)
# One vLLM server (TP=2, GPUs 0,1; same model and settings as the segmentation runs) + the SAM/WAFT client on the third GPU.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; SCENE=${1:-scene0318_00}
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG"; nvidia-smi -L
if [ "$NG" -ge 3 ]; then SRV=0,1; CLI=2; UTIL=0.90; else SRV=0,1; CLI=1; UTIL=0.70; fi
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=$SRV apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization $UTIL --limit-mm-per-prompt '{"image":1}' --port 8000 > ../out/graph_vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
for i in $(seq 1 240); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"
export CUDA_VISIBLE_DEVICES=$CLI
"$ROOT/.venv/bin/python" sn_graph.py "$SCENE" flow && "$ROOT/.venv/bin/python" sn_graph.py "$SCENE" noflow
kill $SRVPID
