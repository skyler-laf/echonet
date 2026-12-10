#!/bin/bash
# Login-node watcher (cluster: at most 2 queued GPU jobs per user, run in submission order; 12 h limit).
# Every 10 min: (re)submit unfinished training runs in order (resume from checkpoint.pt), keeping <= 2 queued.
# The three remaining R3D-18 runs are released only after the R3D ordered sanity run finishes with best
# validation loss < 70 (untrained ~150; R(2+1)D ordered reached 31.7). Then submits finalize.sh once.
# Log: final experiment plan/output/watch.log
cd "$HOME/projects/echonet"
P="final experiment plan"; LOG="$P/output/watch.log"; mkdir -p "$P/output"
RUNS="r3d_ordered:r3d_18:ordered r2p1_minsingle:r2plus1d_18:minsingle r2p1_randpair:r2plus1d_18:randpair r3d_shuffled:r3d_18:shuffled r3d_pair:r3d_18:pair r3d_single:r3d_18:single"
done_run() { grep -q "^44,val," "output/$1_training/log.csv" 2>/dev/null; }
queued() { squeue -h -u "$USER" -n "$1" | grep -q .; }
nq() { squeue -h -u "$USER" | wc -l; }
log() { echo "$(date) $*" >> "$LOG"; }
gate() {  # 0 = pass, 1 = not yet, 2 = failed
  done_run r3d_ordered || return 1
  b=$(grep ",val," output/r3d_ordered_training/log.csv | cut -d, -f3 | sort -g | head -1)
  awk -v b="$b" 'BEGIN{exit !(b < 70)}' && return 0 || return 2
}
log "watcher started (pid $$)"
while true; do
  gate; g=$?
  [ $g -eq 2 ] && [ ! -f "$P/output/.gate_failed" ] && { touch "$P/output/.gate_failed"; log "R3D ordered gate FAILED (best val loss $b): not releasing other R3D runs; needs debugging"; }
  alldone=1
  for r in $RUNS; do
    IFS=: read -r name bb mode <<< "$r"
    done_run "$name" && continue
    alldone=0
    queued "final_$name" && continue
    [[ $name == r3d_* && $name != r3d_ordered && $g -ne 0 ]] && continue
    [ "$(nq)" -ge 2 ] && break
    out=$(sbatch --job-name="final_$name" "$P/train.sh" "$bb" "$mode" "output/${name}_training" 2>&1); log "submit $name: $out"
    sleep 5
  done
  if [ $alldone -eq 1 ]; then
    if [ ! -f "$P/output/.final_submitted" ] && ! queued final_eval; then
      out=$(sbatch "$P/finalize.sh" 2>&1); log "submit finalize: $out"; [[ $out == Submitted* ]] && touch "$P/output/.final_submitted"
    elif [ -f "$P/output/.final_submitted" ] && ! queued final_eval; then
      if [ -f "$P/output/.report_built" ]; then log "report built; watcher exiting"; exit 0; fi
      tries=$(( $(cat "$P/output/.final_tries" 2>/dev/null || echo 0) + 1 )); echo $tries > "$P/output/.final_tries"
      log "finalize ended without building the report (attempt $tries)"
      [ "$tries" -ge 3 ] && { log "giving up"; exit 1; }
      rm "$P/output/.final_submitted"
    fi
  fi
  sleep 600
done
