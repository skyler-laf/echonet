#!/bin/bash
#SBATCH --job-name=phase4_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err
# Runs after both training jobs (the gpu queue chains this user's jobs in submission order).
# Evaluates both models on the fixed Phase 3 clips (validation first, then test once), analyzes,
# and writes phase4/Echonet_Phase4_Report.md.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
for d in single_state_training extreme_pair_training; do
  grep -q "^44,val," output/$d/log.csv || { echo "$d did not finish all 45 epochs"; exit 1; }
done
python phase4/run_eval.py val
python phase4/analyze.py val
python phase4/run_eval.py test
python phase4/analyze.py val test
python phase4/build_final.py
echo "End:   $(date)"
