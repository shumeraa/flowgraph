#!/usr/bin/env bash
#SBATCH -J replica-paths
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 01:30:00
#SBATCH -o out/replica_paths.%j.out
#SBATCH -e out/replica_paths.%j.out
# Camera-path options (round 2: 8 gaze rules) (src/replica_paths.py) on room_0, office_3, apartment_0: render, then videos/maps/stats page.
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources} FLOWGRAPH_DATASET=replica PYTHONUNBUFFERED=1
E=/work/11808/shumera/ls6/envs/habitat; export LD_LIBRARY_PATH=$E/lib:$LD_LIBRARY_PATH
cd "${SLURM_SUBMIT_DIR:-$PWD}/src"
NP=8 $E/bin/python replica_paths.py run "$@"
$E/bin/python replica_paths.py page4
