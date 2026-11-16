#!/bin/bash
# Emit one line per event for the given training runs: Crux job start/exit, first error,
# training start, and each new validation result (ChEMBL/MAD-CORE/MD-frame MAEs).
# Usage: bash jobs/monitor_train.sh r1_F32L3 r1_F64L3
cd "$(dirname "$0")/.." || exit 1
RUNS="$*"
prev_jobs=""
declare -A seen
summarize() {  # last validation line of a run, compact
  python3 - "$1" <<'PY'
import sys, json
run = sys.argv[1]
d = json.loads(open(f"runs/{run}/log.jsonl").read().strip().splitlines()[-1])
c = {k.split("/")[0][:6] + ":" + k.split("/")[1][:5]: round(v, 1) for k, v in d.items() if "/" in k and "mae" in k}
print(f"VAL {run} step {d['step']} {d['time_h']:.2f}h {c}")
PY
}
while true; do
  cur=$(qstat -u "$USER" 2>/dev/null | awk 'NR>5 {print $4, $10}' | sort)
  comm -13 <(echo "$prev_jobs") <(echo "$cur") | sed 's/^/JOB /'
  comm -23 <(echo "$prev_jobs") <(echo "$cur") | awk '{print "JOB-LEFT-QUEUE", $1}'
  prev_jobs=$cur
  for r in $RUNS; do
    f=logs/train_$r.log
    if [ -f "$f" ] && [ -z "${seen[err_$r]}" ] && grep -qE "Traceback|Killed|MemoryError|error:" "$f"; then
      seen[err_$r]=1
      echo "ERROR in $f: $(grep -m1 -E 'Error|Killed|error:' "$f" | cut -c1-200)"
    fi
    if [ -f "$f" ] && [ -z "${seen[start_$r]}" ] && grep -q "structures:" "$f"; then
      seen[start_$r]=1
      echo "STARTED $r: $(grep -m1 'structures:' "$f")"
    fi
    if [ -f "runs/$r/log.jsonl" ]; then
      n=$(wc -l < "runs/$r/log.jsonl")
      if [ "$n" != "${seen[val_$r]}" ]; then
        seen[val_$r]=$n
        summarize "$r"
      fi
    fi
  done
  sleep 60
done
