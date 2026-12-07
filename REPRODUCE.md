# Reproducing the results

This is the full pipeline that produced the released models
(Hugging Face: `Autonomous-Scientific-Agents/uma-distill-painn-organic`). It covers how to get the
data, UMA labeling, three rounds of active learning, training and the benchmarks. The dated log of
what was run, with results and decisions, is in [`PLAN.md`](PLAN.md).

Everything runs on CPU. The original runs used a 256-core node (2× AMD EPYC 7742) for training and
evaluation, plus a PBS cluster of the same nodes for labeling and active learning. Wall times below
refer to that hardware.

## 0. Environment

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
source env.sh        # activates .venv, sets CXX/CC to g++-14, pins OpenMP/BLAS to 1 thread
```

- `torch.compile` (inductor) needs a C++20 compiler. `env.sh` expects `/usr/bin/g++-14`; edit it
  if your compiler lives elsewhere.
- UMA weights are gated on Hugging Face (`facebook/UMA`). Accept the license there and export
  `HF_TOKEN`.
- Set `TORCHINDUCTOR_CACHE_DIR` to a shared directory so that parallel workers reuse compiled kernels.
  The PBS scripts use `$PWD/.inductor_cache`.

## 1. Raw data

| Source | Where | Put it in |
|---|---|---|
| MAD-CORE (CC-BY 4.0), arXiv:2610.21771 | Materials Cloud Archive, record `t2922-k9d07`: the 7 `madcore_*.extxyz.gz` files | `data/raw/madcore/` |
| ChEMBL 37 (CC-BY-SA 3.0) | `https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_chemreps.txt.gz` | `data/raw/chembl/` |

```bash
# MAD-CORE: keep non-periodic, H C N O F P S Cl Br I, 3-40 atoms, even electron count, sane geometry
for f in data/raw/madcore/madcore_*.extxyz.gz; do
  b=$(basename $f .extxyz.gz); python data/extract_madcore.py data/pool_v2/$b.npz $f
done
python data/merge_madcore.py data/pool_v2/madcore_organic.npz data/pool_v2/madcore_*pow*.npz   # 291,728 structures

# ChEMBL seeds: neutral, our elements, 6-40 atoms; 50k stratified by size (586k pass the filter)
python data/chembl_seeds.py data/raw/chembl/chembl_37_chemreps.txt.gz data/pool_v2/chembl_seeds.smi 50000
```

The seed list used for the released models is committed as `data/pool_v2/chembl_seeds.smi`. Its line
order defines every split:

| Seed lines | Used for |
|---|---|
| 0–19,999 | UMA sampling (`labels/chembl_opt`) |
| 20,000–29,999 | MD active learning, round 1 |
| 30,000–34,999 | Optimization active learning, round 1 |
| 35,000–39,999 | Optimization active learning, round 2 |
| 49,000–49,199 | **Benchmark set** (never used in training) |

## 2. UMA labels (teacher: `uma-s-1p2p1`, `omol` task, charge 0, spin 1)

```bash
# MAD-CORE geometries -> UMA energy/forces (mixed compositions, "batch" inference settings)
python teacher/label.py data/pool_v2/madcore_organic.npz labels/madcore --workers 128

# ChEMBL seeds 0-19,999: 3 RDKit conformers each; every step of a UMA BFGS optimization
# (fmax 0.02, <= 40 steps) plus 15 thermal displacements (sigma 0.01-0.08 A). One job per 1,000 seeds:
for off in $(seq 0 1000 19000); do
  qsub -A <allocation> -N s$off -v OFFSET=$off,NSEEDS=1000 jobs/sample_crux.pbs
done
```

Each job writes resumable `chunk_*.npz` files, so a job that hits its walltime can be resubmitted
and only the missing chunks are recomputed.

## 3. Training (`student/train.py`, data-parallel with `torchrun`)

Rounds 1–3 pack their sources into memory-mapped arrays first, so that all ranks share one copy of
the data:

```bash
python data/pack.py labels/packed_r1 labels/madcore labels/chembl_opt runs/r0_F32L3/eval/md_frames.npz
python data/pack.py labels/packed_r2 labels/madcore labels/chembl_opt labels/al_r1 labels/al_opt_r1 \
    runs/r0_F32L3/eval/md_frames.npz runs/r1_F32L3/eval/md_frames.npz
python data/pack.py labels/packed_r3 labels/madcore labels/chembl_opt labels/al_r1 labels/al_opt_r1 \
    labels/al_opt_r2 runs/r0_F32L3/eval/md_frames.npz runs/r1_F32L3/eval/md_frames.npz
```

After packing round 2 or 3, rename the sources in `meta.json` so that the two `md_frames.npz` sources
get distinct validation sets:

- Round 2: `["madcore","chembl_opt","al_md","al_opt","md_r0","md_r1"]`
- Round 3: `["madcore","chembl_opt","al_md","al_opt","al_opt2","md_r0","md_r1"]`

Launch training on one node:

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
torchrun --standalone --nproc_per_node 32 student/train.py --out runs/NAME --threads 4 ARGS
# or on PBS:  qsub -A <allocation> -N NAME -v NAME=NAME,ARGS="..." jobs/train_crux.pbs
```

These are the exact `ARGS` for each released version, read back from the checkpoints:

| Version | Ranks | ARGS |
|---|---|---|
| r0_F32L3 | 16 | `--data labels/madcore labels/chembl_opt --F 32 --layers 3 --rbf 8 --rc 4.0 --bs 32 --lr 0.001 --epochs 30 --wE 1 --wF 10 --eval_every 1000 --ema 0.999` |
| r0_F64L3 | 16 | `--data labels/madcore labels/chembl_opt --F 64 --layers 3 --rbf 16 --rc 5.0 --bs 32 --lr 0.001 --epochs 30 --wE 1 --wF 10 --eval_every 1000 --ema 0.999` |
| r0b_F32L3_w | 12 | as r0_F32L3, plus `--wE 100 --f0 1.0 --src_weights 0.3 0.7` |
| r1_F32L3 | 32 | `--packed labels/packed_r1 --F 32 --layers 3 --rbf 8 --rc 4.0 --bs 32 --lr 0.001 --epochs 10 --wE 100 --wF 10 --f0 1.0 --src_weights 0.15 0.8 0.05 --eval_every 2000 --ema 0.999` |
| r1_F64L3 | 32 | as r1_F32L3 with `--F 64 --rbf 16 --rc 5.0` |
| r2_F32L3 | 32 | `--packed labels/packed_r2 --F 32 --layers 3 --rbf 16 --rc 5.0 --bs 32 --lr 0.001 --epochs 10 --wE 100 --wF 10 --f0 1.0 --src_weights 0.1 0.5 0.2 0.17 0.015 0.015 --eval_every 2000 --ema 0.999` |
| r2_F48L3 | 32 | as r2_F32L3 with `--F 48` |
| **r3_F32L3** | 32 | `--packed labels/packed_r3 --F 32 --layers 3 --rbf 16 --rc 5.0 --bs 32 --lr 0.001 --epochs 10 --wE 100 --wF 10 --f0 1.0 --src_weights 0.08 0.42 0.18 0.12 0.17 0.015 0.015 --eval_every 2000 --ema 0.999` |
| r3_F64L3 | 32 | as r3_F32L3 with `--F 64` |

All runs used `--seed 0 --fmax_filter 15`. The global batch is `bs × ranks`. Round-3 F32 takes about
4.8 h on 32 ranks × 4 threads, and F64 takes about 10 h.

> Round 0 trained on partial label sets that existed at the time: 345,638 structures for r0, and
> 558,560 for r0b. Those snapshots cannot be recreated exactly from the final `labels/` directories.
> Rounds 1–3 can.

## 4. Active learning (between rounds)

```bash
# Round 1, MD (seeds 20,000-29,999): student Langevin MD, 20 ps at 300/600/1000 K; UMA labels the 8 frames
# where a 3-student committee disagrees most, plus the failure frame or the last frame
for off in $(seq 20000 1000 29000); do
  qsub -A <allocation> -N al$off -v OUT=labels/al_r1,MAIN=runs/r1_F32L3/best.pt,\
COMMITTEE="runs/r0b_F32L3_w/best.pt runs/r0_F64L3/best.pt",OFFSET=$off,NSEEDS=1000 jobs/active_crux.pbs
done

# Round 1, optimization (seeds 30,000-34,999): student minimum + 10 UMA BFGS steps from it, all labeled
for off in $(seq 30000 1000 34000); do
  qsub -A <allocation> -N alo$off -v OUT=labels/al_opt_r1,MAIN=runs/r1_F32L3/best.pt,OFFSET=$off,NSEEDS=1000 \
    jobs/active_opt_crux.pbs
done

# Round 2, optimization (seeds 35,000-39,999), using the round-2 student and 20 UMA steps
for off in $(seq 35000 500 39500); do
  qsub -A <allocation> -N alo$off -v OUT=labels/al_opt_r2,MAIN=runs/r2_F32L3/best.pt,OFFSET=$off,NSEEDS=500,\
EXTRA="--n_teacher 20" jobs/active_opt_crux.pbs
done
```

The `md_frames.npz` files come from step 5 below: they hold UMA labels on frames from the benchmark's
own student-MD runs.

> **Caveat: benchmark contamination.** These frames come from the benchmark molecules
> (seeds 49,000–49,199), and rounds 1–3 train on them: 5% of each batch in round 1, and 3% in rounds
> 2–3 (`md_r0` + `md_r1`). The packs split train and validation by formula, so most of these frames
> are in training.
>
> To check the effect, r3_F32L3 was re-benchmarked on 200 untouched molecules (seeds 49,200–49,399,
> `runs/r3_F32L3/eval_clean`). The results match the original set within noise:
>
> | r3_F32L3 | Original set | Clean set |
> |---|---|---|
> | MD stable, 300 K / 600 K | 100 / 100% | 100 / 100% |
> | Force error on its own MD frames | 137 meV/Å | 135 meV/Å |
> | Optimization, median RMSD | 0.18 Å | 0.20 Å |
> | Optimization, median energy above UMA minimum | 72 meV | 66 meV |
>
> Use seeds 49,200 and up for any new benchmark.

```bash
python eval/md_opt.py runs/r3_F32L3/best.pt runs/r3_F32L3/eval_clean --first 49200 --n 200 --md_ps 10
```

## 5. Benchmarks

```bash
# Optimization + MD on 200 held-out molecules (seeds 49,000-49,199), 10 ps at 300/600 K, vs UMA
python eval/md_opt.py runs/r3_F32L3/best.pt runs/r3_F32L3/eval --md_ps 10 --workers 64 --teacher_workers 24
python eval/md_opt.py runs/r3_F32L3/best.pt runs/r3_F32L3/eval_v2 --md_ps 10 --skip_teacher   # MD only

# UMA polish from the student minimum (plain vs student-Hessian-seeded BFGS), 100 molecules
python eval/polish.py runs/r3_F32L3/best.pt runs/r3_F32L3/polish --n 100

# Is a student MD "failure" also what UMA does?
python eval/teacher_md_check.py --ks 49021 49052 49056 49075 49122 --ps 10

# Single-core latency
taskset -c 5 python bench/latency.py runs/r3_F32L3/best.pt

python -m pytest tests/
```

`eval/md_opt.py` scores MD with `TopologyCheck`:

- A bond counts as broken beyond 1.5× the covalent-radius sum.
- A new bond counts as formed below 1.1× the covalent-radius sum.
- An H moving between heavy atoms is a proton transfer, reported but not counted as a failure.

Benchmarks of rounds 0–2 written before 2026-11-14 used an older single-threshold check, which
reported failures that were thermal vibrations. The `eval_v2` results rescore those rounds with the
new check.

## Results

| | r3_F32L3 |
|---|---|
| Energy + forces, 1 core, 21 atoms | 1.03 ms |
| MD stable, 10 ps at 300 K / 600 K | 100% / 100% |
| Opt., student only: median heavy-atom RMSD / energy above UMA minimum | 0.18 Å / 72 meV |
| + 10 Hessian-seeded UMA steps | 0.064 Å / 0.8 meV |

Per-version results are in the Hugging Face repo (`manifest.json`, `models/*/eval*_summary.json`)
and in `PLAN.md`.

## 6. OrbMol teacher (Apache-2.0)

The same pipeline with OrbMol (`orb-v3-conservative-omol`, Orbital Materials, Apache-2.0) as the only
teacher. No UMA label or UMA-trained model is used at any step, so these students carry no FAIR
Chemistry License terms. The teacher is chosen by `MLIP_TEACHER` (`teacher/factory.py`); `env-orb.sh`
activates `.venv-orb` (`requirements-orb.txt`) and sets it.

```bash
source env-orb.sh
# Labels: same scripts and seeds as section 2, new output dirs
python teacher/label.py data/pool_v2/madcore_organic.npz labels/orb_madcore --workers 200
for o in $(seq 0 1000 19000); do
  qsub -A <allocation> -N os$o -v OFFSET=$o,NSEEDS=1000,OUT=labels/orb_chembl_opt,TAG=orb_,ENVSCRIPT=env-orb.sh,WORKERS=128 jobs/sample_crux.pbs
done
# Round 0: pack + train (jobs/orb_r0_chain.sh does both)
python data/pack.py labels/packed_orb_r0 labels/orb_madcore labels/orb_chembl_opt   # names -> madcore, chembl_opt
# Committee for MD active learning (Orb-trained only), on PBS with jobs/train_crux.pbs:
#   orb_r0_F64L3:   --F 64 --epochs 4  (+ round-0 args)
#   orb_r0s1_F32L3: --F 32 --epochs 5 --seed 1
# Active learning, one round: MD (seeds 20,000-29,999) and optimization with 20 OrbMol steps (30,000-39,999)
ALLOC=<allocation> jobs/orb_al_submit.sh
# Round 1
python data/pack.py labels/packed_orb_r1 labels/orb_madcore labels/orb_chembl_opt labels/orb_al_md labels/orb_al_opt
#   names -> madcore, chembl_opt, al_md, al_opt
jobs/orb_r1_train_local.sh                         # F32, 10 epochs
# F64: train_crux.pbs, same args with --F 64 --epochs 8
```

| Version | Training args (all: `--layers 3 --rbf 16 --rc 5.0 --bs 32 --lr 0.001 --wE 100 --wF 10 --f0 1.0 --eval_every 2000 --ema 0.999`) |
|---|---|
| orb_r0_F32L3 | `--packed labels/packed_orb_r0 --F 32 --epochs 10 --src_weights 0.15 0.85` |
| **orb_r1_F32L3** | `--packed labels/packed_orb_r1 --F 32 --epochs 10 --src_weights 0.08 0.42 0.20 0.30` |
| orb_r1_F64L3 | as orb_r1_F32L3 with `--F 64 --epochs 8` |

The benchmark uses the untouched seeds 49,200–49,399, and no student-MD frames are put back into training,
so there is no benchmark contamination:

```bash
source env-orb.sh
python eval/md_opt.py runs/orb_r1_F32L3/best.pt runs/orb_r1_F32L3/eval_clean --first 49200 --n 200 --md_ps 10 --workers 64 --teacher_workers 24
python eval/polish.py runs/orb_r1_F32L3/best.pt runs/orb_r1_F32L3/polish_clean --first 49200 --n 100
```

Each student is measured against its own teacher:

| | orb_r0 F32 | **orb_r1 F32** | orb_r1 F64 | UMA r3 F32 |
|---|---|---|---|---|
| MD stable, 10 ps at 300 K / 600 K | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% |
| Force MAE on its own MD frames (meV/Å) | 273 | 136 | 93 | 135 |
| Opt., median heavy-atom RMSD (Å) | 0.231 | 0.203 | 0.143 | 0.200 |
| Opt., median energy above teacher minimum (meV) | 169 | 61 | 34 | 66 |
| + 10 Hessian-seeded teacher steps (RMSD / dE) | | 0.071 Å / 1.1 meV | | 0.064 Å / 0.8 meV |
| Energy + forces, 1 core, 21 atoms | 1.03 ms | 1.03 ms | 1.76 ms | 1.03 ms |

One active-learning round brought the OrbMol student to the accuracy UMA reached in three.
