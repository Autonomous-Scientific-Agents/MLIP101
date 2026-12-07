#!/bin/bash
# Submit OrbMol AL slices, retrying while the per-project queue limit is hit.
# Usage (repo root): ALLOC=<allocation> jobs/orb_al_submit.sh
cd "$(dirname "$0")/.."
sub() { until qsub -A "${ALLOC:?set ALLOC=<allocation>}" "$@" 2>logs/qsub.err.$$; do grep -q "limit" logs/qsub.err.$$ || { cat logs/qsub.err.$$; return 1; }; sleep 120; done; }
for o in $(seq 30000 500 39500); do   # resumable: finished chunks are skipped
  sub -N oao$o -v OUT=labels/orb_al_opt,MAIN=runs/orb_r0_F32L3/best.pt,OFFSET=$o,NSEEDS=500,ENVSCRIPT=env-orb.sh,TAG=orb_,WORKERS=96,EXTRA="--n_teacher 20" jobs/active_opt_crux.pbs
done
for o in $(seq 20000 500 29500); do
  sub -N oam$o -v OUT=labels/orb_al_md,MAIN=runs/orb_r0_F32L3/best.pt,COMMITTEE="runs/orb_r0_F64L3/best.pt runs/orb_r0s1_F32L3/best.pt",OFFSET=$o,NSEEDS=500,ENVSCRIPT=env-orb.sh,TAG=orb_,WORKERS=96 jobs/active_crux.pbs
done
echo "all submitted $(date)"
