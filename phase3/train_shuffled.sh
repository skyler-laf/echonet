#!/bin/bash
#SBATCH --job-name=phase3_shuf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err

# Task 3 shuffled-frame training. Resumes from output/shuffled_training/checkpoint.pt if present,
# so resubmitting after a time-limit kill continues where it left off.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
mkdir -p output/shuffled_training
echo "Start: $(date)  Node: $(hostname)"
python phase3/train_shuffled.py output/shuffled_training
echo "End:   $(date)"
