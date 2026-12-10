#!/bin/bash
#SBATCH --job-name=phase1_seg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err

set -euo pipefail

source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu

cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
python phase1/segment_lv.py val test
echo "End:   $(date)"
