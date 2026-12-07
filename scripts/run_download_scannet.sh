#!/bin/bash
#SBATCH -A CCR25016
#SBATCH -p development
#SBATCH -N 1 -n 1 -t 02:00:00
#SBATCH -J scannet_dl
#SBATCH -o /work/11808/shumera/ls6/projects/flowgraph/out/slurm_%x_%j.out
R=/work/11808/shumera/ls6/flowgraph_shared_resources
python3 -I /work/11808/shumera/ls6/projects/flowgraph/scripts/download_scannet.py $R/scannet/splits/dev.txt $R/scannet/splits/eval.txt
