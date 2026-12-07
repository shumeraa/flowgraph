#!/usr/bin/env bash
#SBATCH -J fg-sam3all
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=16
#SBATCH -o out/sam3all.%j.out
#SBATCH -e out/sam3all.%j.out
# One job, one VLM load (the 27B load and the SAM 3 weight read are both slow on cold storage, so they overlap):
#   vLLM server (TP=2, GPUs 0,1)  ||  SAM 3 stage 1 on GPU 2
#   then: A labels (HTTP) -> SAM 3 stage 3 -> score (sam3) -> stretch-goal scene graph -> hold the server for reruns (touch out/graph_rerun; touch out/graph_stop to end)
# Dev split only. Needs out/seg_cmp/{vlm_boxes,vlm_vocab}.json from run_seg_compare.sh (reused: the VLM calls do not depend on the mask model).
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; SCENE=${1:-scene0318_00}; PY="$ROOT/.venv/bin/python"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1
nvidia-smi -L; [ "$(nvidia-smi -L | wc -l)" -ge 3 ] || { echo "need 3 GPUs"; exit 1; }
rm -f ../out/graph_stop ../out/graph_rerun
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":1}' --port 8000 > ../out/sam3all_vllm.$SLURM_JOB_ID.log 2>&1 &
SRV=$!
export CUDA_VISIBLE_DEVICES=2
"$PY" -u sn_sam3.py stage1 || exit 1
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "server up ($((i*15)) s after stage 1)"
"$PY" -u sn_maskcls3.py || exit 1
"$PY" -u sn_sam3.py stage3 || exit 1
"$PY" sn_score.py sam3 | tee ../out/seg_cmp/score_sam3.log
export SAM3=1
for m in flow noflow; do "$PY" -u sn_graph.py "$SCENE" $m || echo "sn_graph $m failed"; done
echo "holding the server; touch out/graph_rerun to rerun sn_graph, out/graph_stop to finish"
while [ ! -f ../out/graph_stop ]; do
  if [ -f ../out/graph_rerun ]; then rm ../out/graph_rerun; for m in flow noflow; do "$PY" -u sn_graph.py "$SCENE" $m || echo "sn_graph $m failed"; done; echo "rerun done"; fi
  sleep 10
done
kill $SRV
