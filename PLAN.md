# Distilled organic MLIP: plan (CPU-only)

**Goal:** a small student MLIP for small organic molecules, distilled from UMA (`omol` head).
- Forces in ≤1 ms per molecule on CPU.
- Priorities: MD stability and geometry optimization.

**Hardware:** 2× AMD EPYC 7742 (256 cores), 250 GB RAM, no GPU. Everything runs locally.

## Scope (v1)
- Elements: H C N O F P S Cl Br I.
- Size: ≤ ~60 atoms.
- Charge and spin: neutral, closed-shell.

## Data
**Teacher labels:** UMA latest checkpoint, `omol` head, run on CPU. Throughput sets the label budget.
- Parallel workers: e.g. 32 processes × 8 threads.

**Geometry sources:**
1. **MAD-CORE molecular subset** (Chorna et al., arXiv:2610.21771). A farthest-point-sampled coreset that is diversity-ordered and includes outliers.
   - Filter to: non-periodic structures, allowed elements, ≤60 atoms.
   - Keep only geometries that pass a neutral, closed-shell check.
   - Discard the original labels (r2SCAN/SPACE, a different level of theory) and relabel with UMA.
2. **RDKit conformers** from drug-like SMILES.
   - Sample around them with: teacher MD at 300–1000 K, normal-mode sampling, rattling, and bond stretch/compress.
3. **Optimization trajectories** from the teacher and the student, for geometry-optimization accuracy near minima.
4. **Active learning** from student MD.
   - Trigger: ensemble disagreement or high force spikes.
   - Selection: FPS in student-feature space, to choose which candidates to label.

**Selection principle:** the coreset idea from MAD-CORE. Spend the scarce teacher labels on FPS-diverse structures; this improves tail and outlier errors, which is what MD stability depends on.

## Student
- Architectures:
  - **PaiNN-S:** 3 layers, 64–96 features, 5 Å cutoff.
  - **MACE-S:** L=1, 2 layers.
- Common to both:
  - Forces are conservative (F = −∇E).
  - ZBL repulsion for short-range robustness.
  - O(N²) dense pair computation, which is cheap at N ≤ 60.
- Loss:
  - Energy + forces, weighted 1:100.
  - Hessian-vector products from the teacher on a subset.
- Do the speed proof **first**: measure an untrained model at the target size against the 1 ms budget.

## Evaluation
- Teacher-agreement MAE on energy and forces (held-out molecules).
- Error vs DFT: OMol25 validation subset, SPICE.
- MD stability:
  - Runs: ~1 ns NVT at 300 and 600 K, hundreds of molecules.
  - Metrics: bond-topology changes, energy drift in NVE.
- Geometry optimization:
  - Final-structure RMSD vs the teacher.
  - Energy ranking of conformers.
  - Convergence rate.
  - Frequencies.
- Latency vs atom count on a single core and on a few cores.

## Milestones
1. Environment, teacher on CPU, throughput benchmark, speed proof for the student.
2. Pilot: about 20k molecules, ~200k labels; PaiNN-S; evaluation pipeline.
3. Scale up the data (MAD-CORE subset + conformer sampling); HVP loss; PaiNN-S vs MACE-S.
4. Active-learning rounds driven by MD and optimization until stable.
5. Extensions: charges, more elements, deployment (ASE, OpenMM, LAMMPS).

## Status log
### 2026-11-13
- Teacher: **uma-s-1p2p1**, omol head, neutral singlet, running in `inference_settings='batch'`.
  - The default merged+compiled path only helps for a fixed composition and falls back after any change.
- Throughput: about 60–150 labels/s with 36 single-thread workers, depending on molecule size.
  - Memory is about 2.4 GB per worker.
- MAD-CORE organic subset: **291,728** structures (non-periodic, our 10 elements, 3–40 atoms, even electron count, no overlapping atoms).
  - Mostly ANI-1 and OMol25.
  - Very distorted: the median structure's largest force is about 20 eV/Å.
  - Training drops structures with any force component above 15 eV/Å (`--fmax_filter`).
- ChEMBL 37: 586k neutral organic molecules of 6–40 atoms. 50k seeds picked with a stratified-by-size draw: `data/pool_v2/chembl_seeds.smi`.
- Sampler v2 (`labels/chembl_opt`), per seed:
  - 3 conformers
  - teacher optimization path, every step recorded
  - 15 displacements around each minimum
  - No teacher MD. MD frames come from student-driven active learning (`eval/md_opt.py` writes UMA-labeled student-MD frames).
- Student:
  - Speed: PaiNN under 1 ms at 20 atoms on 1 core with the compiled single-graph energy+forces path.
  - Training is data-parallel via torchrun (16 processes × 4 threads).
- Bugs fixed:
  - `cdist` self-distance on >25 atoms caused NaN.
  - npz members were re-read per chunk.
- Round-0 benchmark (F32 = 32 features / 3 layers / 4 Å cutoff; 200 held-out ChEMBL molecules; `runs/r0_F32L3/eval`):
  - MD, 10 ps: 98.5% stable at 300 K, 97.5% at 600 K.
  - Force error on the student's own MD frames: 252 meV/Å, versus 106 on validation. This shows a distribution gap.
  - Geometry optimization vs UMA: median heavy-atom RMSD 0.30 Å; median energy above the UMA minimum 309 meV. Both poor.
  - Timings were taken under heavy load, so they aren't valid speed numbers.
- Loss reweighting (atom force weight 1/(1+|F|/1 eV/Å), 30% MAD-CORE / 70% ChEMBL sampling, energy weight 100) beats plain squared error at a similar step:
  - ChEMBL energy MAE: 10 vs 44 meV/atom.
  - ChEMBL force MAE: 105 vs 120 meV/Å.
- Sampling moved to Crux batch jobs (`jobs/sample_crux.pbs`), 1,000 seeds per node. Polaris needs interactive MFA and Aurora is unreachable from this session.
- Latency on an idle node, 1 core (`bench/latency.py`):
  - F32 energy+forces: 0.53 ms (9 atoms), 0.76 ms (16), **0.90 ms (21)**, 1.47 ms (33), 1.56 ms (40).
  - ASE adds ~0.5 ms per MD step.
  - F64 is ~2× slower (1.79 ms at 21 atoms).
  - Two changes that got here:
    - Padding the pair list to just above the real count and growing it only when needed (dense N(N−1) padding cost ~35%).
    - `inductor_config.cpp_wrapper=True`, which saves ~0.17 ms per call.
- Round 0b (reweighted loss), final on ChEMBL validation: forces 75.7 meV/Å, energy 6.4 meV/atom (F32).
- Round 1 is training on Crux (`jobs/train_crux.pbs`): 2,000 sampling chunks (20k seeds) + MAD-CORE + round-0 student-MD frames, sampled 15/80/5.
- Round 1, F32 trained on 2.5M structures (`runs/r1_F32L3`).
  - Validation: ChEMBL forces 75.6 meV/Å, energy 5.7 meV/atom. Same as round 0b, so F32 is capacity-limited. F64 is better (70.7 at 25% of training).
  - Benchmark vs round 0:
    - MD stable: 98.0% at 300 K / 96.5% at 600 K (unchanged).
    - Force error on own MD frames: 209 meV/Å (from 252).
    - Optimization RMSD: 0.22 Å (from 0.30).
    - UMA energy at student minimum: 123 meV (from 309). UMA max force there: 0.50 eV/Å.
- Active learning round 1 (`teacher/active.py`, `labels/al_r1`):
  - 10k held-out seeds (20,000–29,999), 20 ps MD at 300/600/1000 K.
  - Committee: r1 F32 (main), r0b F32, r0 F64.
  - UMA labels the top 8 disagreement frames per trajectory, plus failure and last frames.
- Next: active learning for optimization (label student minima and short UMA optimizations from them), then round-2 training.

### 2026-11-13 — AL round 1 status
- MD AL (labels/al_r1): 9/10 jobs done; 1959 chunks, 84,654 UMA frames. Student r1_F32 trajectory failure
  (bond-topology change/collapse within 20 ps): 300 K 1.0%, 600 K 6.5%, 1000 K 70.7%.
  Median committee disagreement 0.47/0.55/0.64 eV/Å. Median UMA max|F| on kept frames 4.6 eV/Å.
- 1.5 h walltime was too short: al29000 (159/200) and all alo* jobs hit it. Raised to 3 h,
  resubmitted (resumable, existing chunks skipped). 530/1000 opt chunks done at resubmit.
- Resubmits done 23:13: MD AL 2000/2000 chunks; opt AL 986/1000 (alo31000 hit 3 h walltime with 14 chunks left; skipped).
- Round-2 pack `labels/packed_r2`: 2,740,553 structures. Sources: madcore 141,724, chembl_opt 2,378,520, al_md 86,435,
  al_opt 129,935, md_r0 1,971, md_r1 1,968. Sampling weights 0.10/0.50/0.20/0.17/0.015/0.015.
- Round-2 training: F32 locally (`runs/r2_F32L3`, 25,361 steps, 0.55 s/step), F48 on Crux (`runs/r2_F48L3`, job r2_F48)
  to test an intermediate size against the 1 ms @ 20 atoms target. r1 F64 still finishing on Crux.
- r1 F64 final (8.8 h on Crux): ChEMBL F 52.3 meV/Å, E 3.8 meV/atom (F32: 75.6 / 5.7); round-0 MD frames F 148 (F32: 200);
  MAD-CORE F 368 (F32: 456). Benchmark running (`runs/r1_F64L3/eval`).
- r1 F64 benchmark: MD stable 98.0/96.5% (same as F32); force MAE on own MD frames 123 meV/Å (F32 r1: 209);
  opt RMSD median 0.137 Å (p90 0.66), UMA dE at student min median 48 meV (p90 207), UMA fmax there 0.31 eV/Å.
- r2 finished ~06:24 (waiter missed it: `pgrep -f` matched its own command line; use file checks instead).
  Val force MAE (meV/Å) F32 / F48: chembl 74.5 / 59.1, al_md 190 / 151, al_opt 63.7 / 50.7, md_r1 151 / 122, madcore 467 / 407.
  Benchmarks running (`runs/r2_F32L3/eval`, `runs/r2_F48L3/eval`).
- MD "failures" are mostly the check, not the model. The same 7 molecules fail in every model; UMA MD (2 ps) trips
  the old check on 4 of them within 0.05-1.2 ps: I...I / Br...Br at 2.95-3.47 A (cutoff 1.25 sum r_cov),
  aldehyde C-H at 1.35 A, O-H...N/O proton transfer. UMA stable 2 ps on 49184, 49056, 49143 (students fail later, 2-6 ps).
- New check `eval/md_opt.py:TopologyCheck` (hysteresis: break > 1.5, form < 1.1 sum r_cov; H owner change =
  proton transfer, reported but not a failure; H dissociation / H2 formation = failure). Rescoring all models (`eval_v2`).
- Rescored MD (new check, 200 mols x 10 ps, `runs/*/eval_v2`), stable at 300 / 600 K:
  r0 F32 100 / 99.0% (I-I and S-N reactions), r1 F32 100 / 100, r2 F32 100 / 100, r1 F64 100 / 100,
  r2 F48 100 / 99.5% (CBr3 Br-Br 2.63 A). Proton transfers in 0.5-2% (49021, 49052, 49056, 49122: intramolecular
  O-H...O/N H-bonds). UMA 10 ps on 49184 also trips the old check (Br-Br 2.99 A at 2.09 / 7.03 ps).
  UMA 10 ps with the new check running on 49021/49052/49056/49075/49122 (`logs/teacher_md_check_v2.jsonl`).
- Status vs targets: MD stability met (at 10 ps, <=600 K). Gap is geometry optimization: r2 F32 RMSD 0.175 A
  (target 0.1), dE at student min 68 meV (target ~20). F64 r1: 0.137 / 48.
- Opt AL round 2 (`labels/al_opt_r2`, r2 F32 student, 5,000 seeds 35,000-39,999, 20 UMA steps): 230,151 frames, 1000/1000 chunks.
- UMA 10 ps, new check, 49075 (CBr3-CHO): stable at 300 and 600 K (old check tripped at 1.18 / 0.33 ps).
- Round 3: `labels/packed_r3` (2,970,704 structures), F32 locally (`runs/r3_F32L3`), weights
  madcore .08 chembl .42 al_md .18 al_opt .12 al_opt2 .17 md_r0/r1 .015 each. Benchmark chained after training.
- UMA 10 ps, new check: no reactions on any event molecule. Proton transfers: 49021 (both T, <0.1 ps), 49052 (both T, 0.5 ps),
  49056 (600 K only, 2.9 ps), 49122 none. r2 F32 matches this except an extra late transfer on 49056 at 300 K (8.2 ps).
- r3 F32 benchmark: MD 100/100% (new check); opt RMSD 0.180 Å (p90 0.70), dE 72 meV (p90 214) -> no gain over r2
  (0.175 / 68). F32 is capacity-limited for optimization.
- Latency, idle node, 1 core, E+F at 21 atoms: F32 1.03 ms, F48 1.38 ms, F64 1.76 ms (40 atoms: 1.81 / 2.51 / 3.31).
- Submitted F64 on round-3 data to Crux (`runs/r3_F64L3`) to see the best accuracy on the full data.
- r3_F64 sat 2 h in the Crux queue; cancelled and moved to this node (started Sun 01:10, 1.33 s/step, ~10 h). Benchmark chained.

### 2026-11-15 — Decision: F32 is the model (user chose option 1)
- Keep F32 (~1 ms @ 21 atoms). For tight minima, finish with a short UMA polish: `student/hybrid_opt.py`
  (`optimize(Z, R0, student_calc, teacher_calc=TeacherCalculator())`), optional BFGS seeded with the student's
  finite-difference Hessian (6N student calls, eigenvalues floored at 0.5 eV/A^2).
- `eval/polish.py`: per step of polish, RMSD / dE vs UMA-only minimum; plain vs Hessian-seeded; UMA-only cost.
  Running on r3 F32, 100 molecules (`runs/r3_F32L3/polish`). r3 F64 keeps training locally for reference only.
- Polish results (r3 F32, 100 mols, `runs/r3_F32L3/polish`). UMA-only from RDKit geometry: median 87.5 UMA steps (mean 98).
  - Student alone: median RMSD 0.186 A, dE 68 meV; 15% meet both targets (<0.1 A, <20 meV).
  - Plain BFGS polish: slow (Hessian guess is generic): after 10 steps 0.188 A / 35 meV; 35% converge in 40.
  - Student-Hessian-seeded polish: after 5 steps 0.119 A / 9.4 meV; 10 steps 0.064 A / 0.8 meV; 20 steps 0.039 A / 0.0 meV.
    80% converge (fmax 0.02) in <=40 steps, median 16; mean 19 UMA steps = 0.20x the UMA-only cost.
    94% end within 20 meV of the UMA-only minimum; most of the rest end in a different, often lower, UMA minimum
    (dE <= 0 with RMSD > 0.1: floppy molecules, different conformer), not a worse one.
  - Default in `hybrid_opt.optimize`: seed_hessian=True.
- r3 F64 (reference): MD 100/100%, opt RMSD 0.145 A (p90 0.60), dE 36 meV (p90 132); ChEMBL F 50.9 meV/A. Still misses targets alone -> polish needed either way; F32 decision stands.
- Deliverables: `README.md` (usage, performance, limitations), `tests/test_hybrid_opt.py` (3 tests; suite 6/6 pass).
  README example on aspirin: student 188 steps, UMA polish hit the 20-step cap without reaching fmax 0.02 (50 s incl. compiles).
- Follow-ups (not started): float64 energy summation (float32 total energy has ~2 meV resolution);
  1000 K stability vs UMA with the new check; smaller-overhead MD integrator (ASE adds ~0.5 ms/step).
- 2026-11-16: pushed hf_release/ (9 versions, code, manifest, FAIR Chemistry License) to private HF repo Autonomous-Scientific-Agents/uma-distill-painn-organic (commit 6236330); verified download, checksums, inference.
- 2026-11-16: clean re-benchmark r3 F32 on seeds 49,200-49,399 (benchmark set was in training via md_frames): MD 100/100%, Fmd 135, RMSD 0.20/0.64, dE 66/232 -> no material contamination effect.

### 2026-12-06 — Second teacher: OrbMol (Apache-2.0)
- Choice: Eastman, Pretti, Markland, arXiv:2601.16331 (15 pretrained MLIPs, SPICE test set, conformer energy MAE):
  UMA-m-1.1 0.53, UMA-s-1.1 0.61, **Orb-v3-omol 0.70**, MACE-OMOL-0 0.90 (not permissive), Egret-1 1.70, AIMNet2 2.55 kcal/mol.
  Orb-v3-conservative-omol (OrbMol) = most accurate with an Apache-2.0 license (package metadata confirmed).
  Wiggle150 (AceFF paper): OrbMol 0.89 vs UMA-s-1.2 0.92 kcal/mol. orbmol-v2 exists (Apache-2.0) but has no independent benchmarks yet.
- CPU cost: ~290 ms per 21-atom call, 1 thread (float32-high = same labels, no CPU speedup).
- OrbMol vs UMA on 4 MMFF geometries: force MAE 0.6-7 meV/A, energies within 7 meV -> teachers agree far better than
  the student fits either (74 meV/A). Expect similar student accuracy; the gain is a clean Apache-2.0 provenance.
- Clean provenance: no UMA-generated geometries. MAD-CORE relabeled (labels/orb_madcore); ChEMBL seeds 0-19,999
  resampled with OrbMol optimizations (labels/orb_chembl_opt, 20 Crux jobs); AL to follow with Orb-trained students.
- Code: teacher/orb.py, teacher/factory.py (MLIP_TEACHER env var, default UMA), env-orb.sh (.venv-orb, orb-models 0.7.0),
  PBS scripts take ENVSCRIPT / OUT / TAG.
- 05:19: orb_madcore 1140/1140 chunks (292k). Orb sampling 15/20 jobs done (~124k frames per 1,000 seeds, ~85 frames/s
  per node with 128 workers). os4000-7000 and os17000 were terminated by the scheduler after 1.5-2.5 min (exit 143,
  35-66 GB of 250 GB used; four at the same moment) -> resubmitted.
- `jobs/orb_r0_chain.sh`: waits for sampling, packs `labels/packed_orb_r0`, trains `runs/orb_r0_F32L3` (r3 recipe,
  src weights madcore 0.15 / chembl 0.85).
- os4000 killed twice (100 GB). Cause: sample.py builds a teacher per seed; each OrbTeacher leaks ~65 MB (measured). Fix: factory caches one Orb instance per process. Resubmitted.

### 2026-12-06 — OrbMol round 0 done; AL launched
- Sampling 2000/2000 chunks (os4000 fixed by the Orb teacher cache). Pack `labels/packed_orb_r0`: 2,518,894 structures
  (madcore 141,739, chembl_opt 2,377,155).
- `runs/orb_r0_F32L3` (r3 recipe, 10 epochs, 3.7 h local): val chembl_opt F 72.3 meV/A, E 5.4 meV/atom; madcore F 457.
  (UMA r1 F32 on the same kind of data: 75.6 / 5.7 / 456.) Benchmark vs OrbMol on clean seeds: `runs/orb_r0_F32L3/eval_clean`.
- Opt AL (`labels/orb_al_opt`, main orb_r0 F32, 20 OrbMol steps, `--n_teacher 20`): jobs oao30000..oao38500 (500 seeds each).
  Offsets 39000 and 39500 still to submit (per-project queue limit).
- Orb-only MD-AL committee training on Crux: `runs/orb_r0_F64L3` (4 epochs), `runs/orb_r0s1_F32L3` (seed 1, 5 epochs).
  No UMA-derived model is used anywhere in the Orb pipeline.
- orb_r0 F32 benchmark vs OrbMol (clean seeds 49200-49399, 200 mols): MD stable 100%/100% (300/600 K), proton transfer 1%/2%;
  force MAE on own MD frames 273 meV/A; opt RMSD median 0.231 A (p90 0.70), OrbMol dE at student min 169 meV (p90 674),
  OrbMol fmax there 0.58 eV/A. Same stage as UMA r0/r1 (MD-frame F 252/209, RMSD 0.30/0.22, dE 309/123); AL should close
  the gap to UMA r3 (135, 0.20, 66). Latency identical to r3 F32 (1.03 ms @ 21 atoms); the 77 ms/opt-step in the summary
  is node contention from the 24 teacher workers, not the model.
- 12-06 evening: committee trained (Crux): orb_r0_F64L3 chembl F 65.9 meV/A, E 4.95; orb_r0s1_F32L3 (5 ep) 84.5 / 6.38.
  Opt AL: 14/18 slices complete (~24.5k frames each); oao30500/36500/37500/38500 killed by PBS at ~2 min (exit 143,
  74 GB; one node twice). Resubmitted with WORKERS=96 + 39000/39500 and MD AL (`labels/orb_al_md`, seeds 20000-29999,
  20 x 500, committee orb_r0_F64L3 + orb_r0s1_F32L3) via `jobs/orb_al_submit.sh` (retries on queue limit).
  PBS logs now tagged: logs/pbs/active[_opt]_orb_<offset>.log (old UMA logs kept).

### 2026-12-07 — OrbMol round 1
- AL complete: `labels/orb_al_md` 2000 chunks, 87,297 frames (20 x 500 seeds 20000-29999, ~4.36k frames/slice);
  `labels/orb_al_opt` 2000 chunks, 491,297 frames (seeds 30000-39999, 20 OrbMol steps).
- Home quota (50 GB hard) hit while packing. Moved `labels/` to the project Eagle space (`/eagle/<project>/$USER/mlip-distill/labels`)
  (rsync + file-list/size check), symlinked back. Home 37.6 GB after.
- `labels/packed_orb_r1`: 3,097,488 structures (madcore 141,739 / chembl_opt 2,377,155 / al_md 87,297 / al_opt 491,297),
  weights 0.08/0.42/0.20/0.30. No student-MD frames from benchmark seeds (avoids the r1-r3 contamination).
- Training: `runs/orb_r1_F32L3` local (10 epochs, `jobs/orb_r1_train_local.sh`); `runs/orb_r1_F64L3` Crux (8 epochs, job orb1_F64).
- orb_r1 F32 benchmark vs OrbMol (clean seeds 49200-49399): MD 100/100%, PT 0/1%; F on own MD frames 136 meV/A;
  opt RMSD 0.203 A (p90 0.62); OrbMol dE at student min 61 meV (p90 248); fmax 0.44. Matches UMA r3 F32 vs UMA
  (135, 0.200, 66, p90 232) after ONE AL round (UMA needed three). Val: chembl F 75.8, al_md 208, al_opt 59.6.
- orb_r1 F32 polish vs OrbMol (100 clean mols, OrbMol-only opt median 88 steps): Hessian-seeded polish 5/10/20 steps ->
  dE median 9.4/1.1/0.0 meV, RMSD 0.15/0.071/0.036 A; 80% converge in 40 steps, median 15. Same as UMA r3 F32 + UMA polish.
- orb_r1 F64 (Crux, 8 ep, 9.3 h): val F chembl 53.8, al_md 152.8, al_opt 43.4, madcore 396 meV/A. Benchmark: runs/orb_r1_F64L3/eval_clean.
- orb_r1 F64 benchmark vs OrbMol (clean): MD 100/100%, F on own MD frames 93 meV/A, opt RMSD 0.143 (p90 0.53), dE 34 meV (p90 147).
- Released (private): HF Autonomous-Scientific-Agents/orbmol-distill-painn-organic (5 versions, Apache-2.0 tag + NOTICE;
  license choice pending user confirmation). GitHub MLIP101 commit f646664 (OrbMol pipeline, REPRODUCE §6).
