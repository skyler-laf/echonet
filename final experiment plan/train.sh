#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err
# Usage: sbatch --job-name=<name> train.sh <backbone> <mode> <output_dir>
# Resumes from <output_dir>/checkpoint.pt if resubmitted after a time-limit kill.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)  Args: $*"
python "final experiment plan/train_final.py" "$1" "$2" "$3"
echo "End:   $(date)"
