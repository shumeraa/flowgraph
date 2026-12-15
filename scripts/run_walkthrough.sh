#!/usr/bin/env bash
#SBATCH -J fg-walk
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=8
#SBATCH -o out/walkthrough.%j.out
#SBATCH -e out/walkthrough.%j.out
# Walkthrough of one ScanNet scene: every intermediate output is kept in walkthrough/<scene>/ (git-ignored), then stitched into visual_summary/.
# Usage: mkdir -p out && sbatch scripts/run_walkthrough.sh <scene> [<scene> ...]      (extra capture flags: FLAGS='--m1 --m2 --m3')
# Several scenes share one VLM load; a scene whose visual_summary/overview.jpg exists is skipped, so a resubmit continues.
SCENES="${*:?usage: sbatch scripts/run_walkthrough.sh <scene> [<scene> ...]}"; FLAGS=${FLAGS:-}
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources}; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; cd "$ROOT/src"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

for SCENE in $SCENES; do [ -f "$WORK/scannet/extracted/$SCENE/meta.json" ] || $PY ../scripts/extract_frames.py "$SCENE" || exit 1; done

NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG"
if [ "$NG" -ge 3 ]; then SRV=0,1; CLI=2; UTIL=0.80; else SRV=0,1; CLI=1; UTIL=0.70; fi
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=$SRV apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization $UTIL --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > ../out/walkthrough_vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up after $((i*15)) s"

export CUDA_VISIBLE_DEVICES=$CLI
for SCENE in $SCENES; do
  [ -f "../walkthrough/$SCENE/visual_summary/overview.jpg" ] && { echo "$SCENE done already, skipped"; continue; }
  echo "=== $SCENE $(date +%T)"
  $PY sg_gtrel.py "$SCENE"                                  # GT relations from the 3D annotations (CPU) -> out/sg_gt2/<scene>.json, used by 05_vs_gt
  $PY sg_walkthrough.py capture "$SCENE" $FLAGS             # -> walkthrough/<scene>/, ends by building visual_summary/
  mkdir -p "../walkthrough/$SCENE/logs"
done
echo "=== all done $(date +%T)"
kill $SRVPID
for SCENE in $SCENES; do cp "../out/walkthrough.$SLURM_JOB_ID.out" "../out/walkthrough_vllm.$SLURM_JOB_ID.log" "../walkthrough/$SCENE/logs/" 2>/dev/null; done
