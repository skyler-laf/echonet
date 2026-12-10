#!/bin/bash
#SBATCH --job-name=phase3_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err

# Runs after the Task 3 training job (the gpu queue runs this user's jobs one at a time, in order).
# Evaluates the shuffle-trained model on the fixed Task 1 clips / shuffle seeds, then rebuilds
# "phase3/Echonet_Phase3_Report.md" with Task 3 filled in.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
grep -q "^44,val," output/shuffled_training/log.csv || { echo "Task 3 training did not finish all 45 epochs"; exit 1; }
python phase3/run_eval.py --task3 val test
python phase3/analyze.py --task3 val test
python phase3/build_final.py
echo "End:   $(date)"
