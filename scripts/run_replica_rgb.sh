#!/usr/bin/env bash
#SBATCH -J replica-rgb
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A CCR25016
#SBATCH -t 02:00:00
#SBATCH -o out/replica_rgb.%j.out
#SBATCH -e out/replica_rgb.%j.out
# Replica: rewrite rgb/*.jpg of all rendered scenes with the real PTex textures (src/replica_ptex.py), then rebuild the camera-path figure.
# Resumable (finished scenes have extracted/<scene>/.rgb_ptex). Usage from the repo root: sbatch scripts/run_replica_rgb.sh [scene ...]
export FLOWGRAPH_DATA=${FLOWGRAPH_DATA:-/work/11808/shumera/ls6/flowgraph_shared_resources} FLOWGRAPH_DATASET=replica PYTHONUNBUFFERED=1
E=/work/11808/shumera/ls6/envs/habitat; export LD_LIBRARY_PATH=$E/lib:$LD_LIBRARY_PATH
cd "${SLURM_SUBMIT_DIR:-$PWD}/src"
$E/bin/python replica_data.py rgb "$@"
$E/bin/python replica_data.py figure
