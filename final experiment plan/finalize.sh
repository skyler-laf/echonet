#!/bin/bash
#SBATCH --job-name=final_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=05:00:00
#SBATCH --output=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.out
#SBATCH --error=/mnt/cv_data/users/skylerlafisca/logs/%x-%j.err
# After all six training runs: validation first (with implementation checks), then test evaluated once,
# analysis, and the filled-in report.
set -euo pipefail
source /mnt/cv_data/software/miniconda3/etc/profile.d/conda.sh
conda activate echonet-gpu
cd "$HOME/projects/echonet"
echo "Start: $(date)  Node: $(hostname)"
for d in r3d_ordered r2p1_minsingle r2p1_randpair r3d_shuffled r3d_pair r3d_single; do
  grep -q "^44,val," output/${d}_training/log.csv || { echo "$d did not finish all 45 epochs"; exit 1; }
done
P="final experiment plan"
python "$P/run_eval.py" val
python "$P/analyze_final.py" val
python - <<'PY'
import sys, pandas as pd
d = pd.read_csv("final experiment plan/output/val_clip_predictions.csv")
p5 = pd.read_csv("phase 5/output/val_clip_predictions.csv"); p5 = p5[p5.Condition == "MinArea"]
m = d[d.Condition == "MinSingle"].merge(p5, on=["Filename", "Clip"], suffixes=("", "_p5"))
ok = (len(m) == 3 * 1279 and (m.Start == m.Start_p5).all() and (m.Frames.astype(int) == m.Frame).all()
      and d.Filename.nunique() == 1279 and d.Pred.notna().all())
print("validation checks (MinSingle frame == Phase 5 MinArea frame, 1279 videos):", "PASS" if ok else "FAIL", len(m))
sys.exit(0 if ok else 1)
PY
python "$P/run_eval.py" test
python "$P/analyze_final.py" val test
python "$P/build_report.py"
echo "End:   $(date)"
