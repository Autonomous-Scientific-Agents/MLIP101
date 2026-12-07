# mlip-distill

A fast interatomic potential for small neutral organic molecules (H C N O F P S Cl Br I, up to ~40 atoms),
distilled from UMA (`uma-s-1p2p1`, `omol` head, neutral singlet). CPU only.

**Model to use:** `r3_F32L3` (PaiNN, 32 features, 3 layers, 5 Å cutoff). The weights for all
versions are on Hugging Face at
[`Autonomous-Scientific-Agents/uma-distill-painn-organic`](https://huggingface.co/Autonomous-Scientific-Agents/uma-distill-painn-organic):

```bash
huggingface-cli download Autonomous-Scientific-Agents/uma-distill-painn-organic --local-dir hf
# then use hf/models/r3_F32L3/best.pt in place of runs/r3_F32L3/best.pt below
```

To rebuild everything from raw data (labels, active learning, training, benchmarks), see
[`REPRODUCE.md`](REPRODUCE.md). [`PLAN.md`](PLAN.md) is the dated log of runs, results and decisions.

## Setup

```bash
source env.sh   # venv, g++-14 for torch.compile, 1 thread for OpenMP/BLAS
```

## Use

```python
from student.calculator import StudentCalculator
atoms.calc = StudentCalculator("runs/r3_F32L3/best.pt")   # ASE calculator: energy + forces
```

The first call for a given atom count compiles, which takes a few seconds. Later calls reuse the compiled graph.

### Geometry optimization (student, optionally finished with UMA)

```python
from student.hybrid_opt import optimize, TeacherCalculator
R, info = optimize(Z, R0, StudentCalculator("runs/r3_F32L3/best.pt"))                    # student only
R, info = optimize(Z, R0, StudentCalculator("runs/r3_F32L3/best.pt"),
                   teacher_calc=TeacherCalculator(), teacher_steps=20)                     # + UMA polish
```

The polish runs UMA BFGS from the student minimum, starting from the student's Hessian. Create one
`TeacherCalculator` per composition, because UMA's fast path assumes a fixed composition.

## Performance (200 held-out ChEMBL molecules; reference = UMA)

| | F32 (shipped) |
|---|---|
| Energy + forces, 1 core | 0.52 ms (9 atoms), 0.82 (16), **1.03 (21)**, 1.72 (33), 1.81 (40) |
| ASE MD step | about 0.5 ms more than energy + forces |
| MD stable, 10 ps at 300 K / 600 K | 100% / 100% |
| Force MAE, ChEMBL validation | 74 meV/Å |
| Optimization, student only: median heavy-atom RMSD / energy above UMA minimum | 0.18 Å / 72 meV |
| + 10 Hessian-seeded UMA steps | 0.064 Å / 0.8 meV |
| UMA calls per optimization, mean: hybrid / UMA alone | 19 / 98 |

MD stability uses `eval/md_opt.py:TopologyCheck`:

- A bond counts as broken beyond 1.5× the covalent-radius sum.
- A new bond counts as formed below 1.1× the covalent-radius sum.
- Proton transfers are reported but not counted as failures, because UMA makes the same transfers.

## OrbMol-distilled version (Apache-2.0)

The same model distilled from OrbMol (`orb-v3-conservative-omol`, Apache-2.0) instead of UMA, with no
UMA-derived data or model anywhere in its pipeline. Accuracy against its own teacher matches the UMA
student against UMA (see `REPRODUCE.md` §6): MD 100% stable at 300/600 K, optimization median 0.20 Å /
61 meV for `orb_r1_F32L3`, 0.14 Å / 34 meV for `orb_r1_F64L3`. Weights:
[`Autonomous-Scientific-Agents/orbmol-distill-painn-organic`](https://huggingface.co/Autonomous-Scientific-Agents/orbmol-distill-painn-organic).
Use it exactly like the UMA model; for the polish, `source env-orb.sh` so `TeacherCalculator` uses OrbMol
(any composition can share one instance).

## Limitations

- Neutral closed-shell molecules only, at most ~40 atoms, elements listed above.
- Energy is float32, about 2 meV resolution at a total of ~1e4 eV. Forces are unaffected.
- At 1000 K the student often breaks molecules; this has not been checked against UMA.
- Optimization error with the student alone is set by model size (F64 alone: 0.145 Å / 36 meV at 1.8 ms).
  Use the UMA polish when you need tight minima.

## Reproduce

| Step | Code |
|---|---|
| Data | `data/extract_madcore.py`, `data/chembl_seeds.py` → `teacher/label.py`, `teacher/sample.py` |
| Active learning | `teacher/active.py` (MD), `teacher/active_opt.py` (optimization) |
| Pack | `data/pack.py` → `labels/packed_r3` |
| Train | `student/train.py` (`torchrun`; arguments in `PLAN.md` and `logs/train_*.log`) |
| PBS jobs for Crux | `jobs/*.pbs` |
| Evaluate | `eval/md_opt.py`, `eval/polish.py`, `eval/teacher_md_check.py`, `bench/latency.py` |
| Tests | `python -m pytest tests/` |

`PLAN.md` holds the full dated log of rounds, results and decisions.
