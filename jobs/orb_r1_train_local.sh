#!/bin/bash
cd "$(dirname "$0")/.." && source env-orb.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_CACHE_DIR=$PWD/.inductor_cache
torchrun --standalone --nproc_per_node 32 student/train.py --out runs/orb_r1_F32L3 --threads 4 --F 32 --epochs 10 --packed labels/packed_orb_r1 --layers 3 --rbf 16 --rc 5.0 --bs 32 --lr 0.001 --wE 100 --wF 10 --f0 1.0 --src_weights 0.08 0.42 0.20 0.30 --eval_every 2000 --ema 0.999 > logs/train_orb_r1_F32L3.log 2>&1
echo "train exit $? $(date)"
