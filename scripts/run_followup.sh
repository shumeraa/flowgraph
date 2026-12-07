#!/usr/bin/env bash
#SBATCH -J fg-follow
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH --cpus-per-task=16
#SBATCH -o out/followup.%j.out
#SBATCH -e out/followup.%j.out
# Follow-up: extra tracker variants (dense dev scenes), then scene graphs for scene0318_00 and scene0579_00. Dev split only.
WORK=/work/11808/shumera/ls6/flowgraph_shared_resources
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$ROOT/src"; PY="$ROOT/.venv/bin/python"
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 OPENCV_FOR_THREADS_NUM=1
nvidia-smi -L; [ "$(nvidia-smi -L | wc -l)" -ge 3 ] || { echo "need 3 GPUs"; exit 1; }
rm -f ../out/bi_stop ../out/bi_cmd
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT/src" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":1}' --port 8000 > ../out/followup_vllm.$SLURM_JOB_ID.log 2>&1 &
SRV=$!
export CUDA_VISIBLE_DEVICES=2 SAM3=1
echo "STAGE trackvar2 start"; TV_VARS=safe,relink_hi,safe_relink_hi,safe_relink_vhi TV_OUT=trackvar2 "$PY" -u sn_trackvar.py | tee ../out/seg_cmp/score_trackvar2.log || echo "STAGE trackvar2 FAILED"
for i in $(seq 1 480); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; sleep 15; done
echo "STAGE server up"
for m in flow noflow; do echo "STAGE graph base $m"; "$PY" -u sn_graph.py scene0579_00 $m || echo "STAGE graph FAILED"; done
echo "STAGE all done; holding (out/bi_cmd, out/bi_stop)"
while [ ! -f ../out/bi_stop ]; do
  if [ -f ../out/bi_cmd ]; then mv ../out/bi_cmd ../out/bi_cmd.run; bash ../out/bi_cmd.run; echo "STAGE cmd done"; fi
  sleep 10
done
kill $SRV
