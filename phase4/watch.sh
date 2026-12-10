#!/bin/bash
# Login-node watcher (cluster allows only 2 queued GPU jobs per user, and chains them in order).
# Every 10 min: resubmit an unfinished training run if its job is gone (resumes from checkpoint.pt);
# once both runs are complete or queued, submit finalize.sh exactly once. Log: phase4/output/watch.log
cd "$HOME/projects/echonet"
LOG=phase4/output/watch.log
done_run() { grep -q "^44,val," "output/$1/log.csv" 2>/dev/null; }
queued() { squeue -h -u "$USER" -n "$1" | grep -q .; }
submit() { out=$(sbatch "$1" 2>&1); echo "$(date) sbatch $1: $out" >> $LOG; [[ $out == Submitted* ]]; }
while true; do
  for pair in "phase4_single:single_state_training:phase4/train_single.sh" "phase4_pair:extreme_pair_training:phase4/train_pair.sh"; do
    IFS=: read -r name dir script <<< "$pair"
    if ! done_run "$dir" && ! queued "$name"; then submit "$script"; sleep 5; fi
  done
  if ! queued phase4_final && ! queued phase4_single && [ ! -f phase4/output/.final_submitted ]; then
    submit phase4/finalize.sh && touch phase4/output/.final_submitted
  fi
  if [ -f phase4/output/.final_submitted ] && ! queued phase4_final; then
    if [ phase4/Echonet_Phase4_Report.md -nt phase4/output/.final_submitted ]; then
      echo "$(date) report built; watcher exiting" >> $LOG; exit 0
    fi
    tries=$(( $(cat phase4/output/.final_tries 2>/dev/null || echo 0) + 1 )); echo $tries > phase4/output/.final_tries
    echo "$(date) finalize ended without building the report (attempt $tries)" >> $LOG
    [ "$tries" -ge 3 ] && { echo "$(date) giving up" >> $LOG; exit 1; }
    rm phase4/output/.final_submitted
  fi
  sleep 600
done
