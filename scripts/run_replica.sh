#!/usr/bin/env bash
#SBATCH -J replica-eval
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 48:00:00
#SBATCH --cpus-per-task=128
#SBATCH -o out/replica_run.%j.out
#SBATCH -e out/replica_run.%j.out
# Replica eval, all three stages, on one node (vLLM on GPUs 0,1; workers on GPU 2). Needs scripts/run_replica_render.sh first.
# All 18 scenes are graded; nothing is tuned on Replica (DINOv2 threshold = 0.60, the ScanNet dev pick).
#  1. VLM + SAM:  evals/vlm_sam_eval/run.py  (base, m1, pass2, tiles, fill)            -> evals/vlm_sam_eval/results_replica/
#  2. Tracking:   evals/permanence_eval/perm.py (waft, gap8, m2, dino_XX, dino_vlm)    -> evals/permanence_eval/results_replica/
#  3. Graphs:     src/graph_run.py, all 25 detection x tracking pipelines ("<det>+<track>", base = base+waft), graded by src/graph_eval.py
# Smoke test: sbatch -p gpu-a100-dev -t 2:00:00 --export=ALL,FLOWGRAPH_SCENES=room_0,PIPES=base+waft scripts/run_replica.sh
# Every step is resumable (finished scenes are skipped): resubmit if it runs out of time. STAGES="1 2 3" by default.
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources} FLOWGRAPH_DATASET=replica; WORK=$FLOWGRAPH_DATA
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; PY="$ROOT/.venv/bin/python"; NW=${NW:-3}; STAGES=${STAGES:-"1 2 3"}
L=$WORK/replica/logs; mkdir -p $L
export VSE_THREADS=${VSE_THREADS:-8} HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module load tacc-apptainer/1.4.1
export APPTAINERENV_HF_HOME=$WORK/hf_cache APPTAINERENV_VLLM_CACHE_ROOT=$WORK/vllm_cache APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 apptainer exec --nv --cleanenv --bind "$WORK:$WORK" --bind "$ROOT:$ROOT" --pwd "$ROOT" "$WORK/containers/vllm-0.18.0.sif" \
  vllm serve Qwen/Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 8192 --seed 0 --enable-prefix-caching \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 --limit-mm-per-prompt '{"image":6}' --port 8000 > $L/vllm.$SLURM_JOB_ID.log 2>&1 &
SRVPID=$!
cat $WORK/hf_cache/hub/models--facebook--sam3/snapshots/*/*.safetensors > /dev/null 2>&1 &     # warm the page cache while the server loads
for i in $(seq 1 360); do curl -s localhost:8000/v1/models >/dev/null 2>&1 && break; kill -0 $SRVPID 2>/dev/null || { echo "server died"; exit 1; }; sleep 10; done
echo "server up after $((i*10)) s"

workers() {   # $1 = log tag, rest = command (run in its own directory); NW copies on GPU 2
  local tag=$1; shift; local P=(); for k in $(seq 1 $NW); do CUDA_VISIBLE_DEVICES=2 "$@" > $L/$tag.$SLURM_JOB_ID.$k.log 2>&1 & P+=($!); done; wait "${P[@]}"
}
if [[ " $STAGES " == *" 1 "* ]]; then
  echo "=== stage 1 $(date +%T)"; (cd evals/vlm_sam_eval && workers stage1 $PY run.py work)
  (cd evals/vlm_sam_eval && $PY run.py status && $PY score.py > $L/score1.log 2>&1); tail -3 $L/score1.log
fi
if [[ " $STAGES " == *" 2 "* ]]; then
  echo "=== stage 2 $(date +%T)"; (cd evals/permanence_eval && NW=$NW workers stage2 $PY perm.py work)
  (cd evals/permanence_eval && $PY perm.py status && $PY perm_score.py > $L/score2.log 2>&1); tail -3 $L/score2.log
fi
if [[ " $STAGES " == *" 3 "* ]]; then
  NAMES=""
  ALL=""; for d in base m1 pass2 tiles fill; do for t in waft gap8 m2 dino dino_vlm; do ALL="$ALL $d+$t"; done; done
  for n in ${PIPES:-$ALL}; do                                            # PIPES="base+waft" for a smoke test
    d=${n%+*}; t=${n#*+}; NAMES="$NAMES $n"; echo "=== stage 3 $n $(date +%T)"
    (cd src && workers stage3_$n $PY graph_run.py work $n --det $d --track $t) & P=$!; wait $P     # not a bare wait: the server never exits
  done
  (cd src && $PY graph_eval.py $NAMES > $L/score3.log 2>&1); cat $L/score3.log
fi
kill $SRVPID; echo "=== done $(date +%T)"
