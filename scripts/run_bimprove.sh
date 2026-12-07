#!/usr/bin/env bash
#SBATCH -J fg-bimp
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=16
#SBATCH -o out/bimprove.%j.out
#SBATCH -e out/bimprove.%j.out
# Improving Option B (VLM boxes -> SAM 3) and the flow tracker. Dev split only. One job, one VLM load; stages are resumable.
#   GPU 2 (no VLM needed) : sn_bimprove sam  (SAM prompt variants)          while the vLLM server (GPUs 0,1) loads
#   then, server up       : sn_bimprove vlm  (pass2, tiles, dense B)
#   then GPU 2            : sam2 -> temporal (flow fill/filter) -> sn_trackvar (tracker variants) -> score
#   then hold the server: put a shell command in out/bi_cmd to run it inside the job (env is set), touch out/bi_stop to end.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; PY="$ROOT/.venv/bin/python"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 OPENCV_FOR_THREADS_NUM=1
nvidia-smi -L; [ "$(nvidia-smi -L | wc -l)" -ge 3 ] || { echo "need 3 GPUs"; exit 1; }
rm -f ../out/bi_stop ../out/bi_cmd
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":1}' --port 8000 > ../out/bimprove_vllm.$SLURM_JOB_ID.log 2>&1 &
SRV=$!
export CUDA_VISIBLE_DEVICES=2
echo "STAGE sam start"; "$PY" -u sn_bimprove.py sam || echo "STAGE sam FAILED"
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "STAGE server up ($((i*15)) s after sam)"
echo "STAGE vlm start"; "$PY" -u sn_bimprove.py vlm || echo "STAGE vlm FAILED"
echo "STAGE sam2 start"; "$PY" -u sn_bimprove.py sam2 || echo "STAGE sam2 FAILED"
echo "STAGE score start"; "$PY" -u sn_bimprove.py score | tee ../out/seg_cmp/score_bimprove.log || echo "STAGE score FAILED"
echo "STAGE temporal start"; "$PY" -u sn_bimprove.py temporal | tee ../out/seg_cmp/score_temporal.log || echo "STAGE temporal FAILED"
echo "STAGE trackvar start"; "$PY" -u sn_trackvar.py | tee ../out/seg_cmp/score_trackvar.log || echo "STAGE trackvar FAILED"
echo "STAGE all done; holding (out/bi_cmd, out/bi_stop)"
while [ ! -f ../out/bi_stop ]; do
  if [ -f ../out/bi_cmd ]; then mv ../out/bi_cmd ../out/bi_cmd.run; bash ../out/bi_cmd.run; echo "STAGE cmd done"; fi
  sleep 10
done
kill $SRV
