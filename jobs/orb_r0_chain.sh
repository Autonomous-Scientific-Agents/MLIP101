#!/bin/bash
# Wait for OrbMol sampling, then pack and train the round-0 OrbMol student on this node.
cd "$(dirname "$0")/.." || exit 1
until [ $(qstat -u $USER 2>/dev/null | grep -c " os[0-9]") -eq 0 ]; do sleep 120; done
n=$(ls labels/orb_chembl_opt | grep -c '^chunk_[0-9]*.npz$')
echo "sampling done $(date +%H:%M): $n/2000 chunks"
[ "$n" -eq 2000 ] || { echo "incomplete sampling, stopping"; exit 1; }
source env-orb.sh
python data/pack.py labels/packed_orb_r0 labels/orb_madcore labels/orb_chembl_opt > logs/pack_orb_r0.log 2>&1 || { echo "pack failed"; exit 1; }
python - <<'PY'
import json; p="labels/packed_orb_r0/meta.json"; m=json.load(open(p)); m["names"]=["madcore","chembl_opt"]; json.dump(m,open(p,"w"),indent=1)
print("packed", m["n_structures"], m["per_source"])
PY
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_CACHE_DIR=$PWD/.inductor_cache
torchrun --standalone --nproc_per_node 32 student/train.py --out runs/orb_r0_F32L3 --threads 4 --F 32 --layers 3 --rbf 16 --rc 5.0 \
  --packed labels/packed_orb_r0 --src_weights 0.15 0.85 --f0 1.0 --wE 100 --wF 10 --epochs 10 --bs 32 --eval_every 2000 --ema 0.999 \
  > logs/train_orb_r0_F32L3.log 2>&1
echo "train exit $? $(date +%H:%M)"; grep -c Traceback logs/train_orb_r0_F32L3.log
