#!/usr/bin/env bash
#SBATCH -J replica-render
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH -o out/replica_render.%j.out
#SBATCH -e out/replica_render.%j.out
# Replica: unpack (once), render camera paths + GT for all 18 scenes (habitat-sim on GPU), relation GT, camera-path figure.
# Resumable: unpacked data and finished scenes are skipped. Usage from the repo root: sbatch scripts/run_replica_render.sh [scene ...]
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources} FLOWGRAPH_DATASET=replica PYTHONUNBUFFERED=1
R=$FLOWGRAPH_DATA/replica; ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; HPY=/work/11808/shumera/ls6/envs/habitat/bin/python; PY=$ROOT/.venv/bin/python
mkdir -p $R/logs
set -e
if [ ! -f $R/raw/data/.unpacked ]; then
  mkdir -p $R/raw/data; cd $R/raw/tar
  if command -v pigz >/dev/null; then cat replica_v1_0.tar.gz.part?? | pigz -d -p 16 | tar -xC $R/raw/data; else cat replica_v1_0.tar.gz.part?? | tar -xzC $R/raw/data; fi
  unzip -qn additional_habitat_configs.zip -d $R/raw/data; touch $R/raw/data/.unpacked; cd $ROOT
fi
ls $R/raw/data
cd $ROOT/src; export LD_LIBRARY_PATH=/work/11808/shumera/ls6/envs/habitat/lib:$LD_LIBRARY_PATH
SC="$*"; [ -z "$SC" ] && SC=$(cat $ROOT/splits/replica.txt)
printf "%s\n" $SC | xargs -P ${NP:-6} -I{} sh -c "$HPY replica_data.py render {} > $R/logs/render_{}.log 2>&1 || echo 'render failed: {}'"
grep -h "frames" $R/logs/render_*.log
for s in $(ls $R/extracted); do $PY sg_gtrel.py $s > /dev/null 2>&1 || echo "relation GT failed: $s"; done
$HPY replica_data.py figure
$HPY replica_paths.py final                                             # approval material: paths_test/final/
