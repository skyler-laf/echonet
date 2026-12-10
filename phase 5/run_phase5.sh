#!/bin/bash
#SBATCH --job-name=phase5_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err
# Phase 5 (evaluation only, no training): validation first; the test split is evaluated once,
# and only if the validation implementation checks pass.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
python "phase 5/run_eval.py" val
python "phase 5/analyze.py" val
python - <<'EOF'
import json, sys
c = json.load(open("phase 5/output/results.json"))["val"]["checks"]
ok = (c["pair_frame_mismatches"] == 0 and c["starts_match_phase4"] and c["max_frame_is_max"]
      and c["min_frame_is_min"] and c["zero_area_range_clips"] == 0 and c["nonfinite_predictions"] == 0
      and c["single0_frames_match"] and c["single0_max_abs_pred_diff"] < 1e-2 and c["eligible"] == 1279)
print("validation implementation checks:", "PASS" if ok else "FAIL", c)
sys.exit(0 if ok else 1)
EOF
python "phase 5/run_eval.py" test
python "phase 5/analyze.py" val test
python "phase 5/build_report.py"
echo "End:   $(date)"
