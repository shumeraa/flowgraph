#!/usr/bin/env bash
#SBATCH -J fg-scene
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/scene.%j.out
#SBATCH -e out/scene.%j.out
# One ScanNet scene end to end: extract frames (if needed) -> vLLM server (Qwen3.8-27B, GPUs 0,1) -> scene graph (SAM 3 + WAFT on GPU 2)
# -> GT relations -> score.   Usage: mkdir -p out && sbatch scripts/run_scene.sh <scene> [variant=rel]
# Env: FLAGS = sg_pipeline.py flags (default: WAFT tracker only, relation prompt v1, dump.json for offline scoring);
#      FLOWGRAPH_DATA = data root (default: the shared resources folder).
SCENE=${1:?usage: sbatch scripts/run_scene.sh <scene> [variant]}; VARIANT=${2:-rel}
FLAGS=${FLAGS:---no-m1 --no-m2 --no-m3 --rel-prompts v1 --dump}
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources}; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

[ -f "$WORK/scannet/extracted/$SCENE/meta.json" ] || $PY ../scripts/extract_frames.py "$SCENE" || exit 1

NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG"
if [ "$NG" -ge 3 ]; then SRV=0,1; CLI=2; UTIL=0.80; else SRV=0,1; CLI=1; UTIL=0.70; fi
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=$SRV apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization $UTIL --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > ../out/vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"

export CUDA_VISIBLE_DEVICES=$CLI
$PY sg_pipeline.py "$SCENE" --human queue --variant "$VARIANT" $FLAGS      # -> out/sg/<scene>/<variant>/
$PY sg_gtrel.py "$SCENE"                                                   # GT relations from the 3D annotations -> out/sg_gt2/<scene>.json
$PY sg_relscore.py "$VARIANT"                                              # precision / recall of the graph's relations against that GT
kill $SRVPID
