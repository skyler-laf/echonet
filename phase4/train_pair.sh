#!/bin/bash
#SBATCH --job-name=phase4_pair
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
# Task 2. Frame-level LV areas for TRAIN (frozen Phase 1 segmentation), then extreme-pair training.
# Resumes from checkpoint.pt if resubmitted after a time-limit kill.
[ -f phase4/output/train_size.csv ] || python phase4/segment_train.py
python phase4/train_p4.py pair output/extreme_pair_training
echo "End:   $(date)"
