---
license: apache-2.0
library_name: pytorch
tags:
  - chemistry
  - interatomic-potential
  - mlip
  - molecular-dynamics
  - knowledge-distillation
  - painn
---

# PaiNN student distilled from OrbMol, for small organic molecules

A fast machine-learned interatomic potential for small neutral organic molecules: H C N O F P S Cl Br I,
up to about 40 atoms. It was trained as a student of OrbMol (`orb-v3-conservative-omol`, Orbital Materials,
Apache-2.0; charge 0, spin 1) by knowledge distillation on OrbMol energies and forces, with active learning.
It runs on CPU and computes energy and forces in about 1 ms for a 20-atom molecule on one core.

No UMA-generated label, geometry or model was used anywhere in this pipeline.

**Recommended model:** `models/orb_r1_F32L3/best.pt`. This is PaiNN with 32 features per atom,
3 message-passing layers, 16 radial basis functions and a 5 Å cutoff. It has 40k parameters,
and forces are conservative (F = −∇E).

Code and full reproduction steps: https://github.com/Autonomous-Scientific-Agents/MLIP101 (`REPRODUCE.md` §6)

## Quick start

```bash
pip install torch ase numpy rdkit      # + orb-models only for the optional OrbMol polish (requirements-orb.txt)
```

`torch.compile` needs a C++ compiler with C++20 support, such as g++ ≥ 10. If your default compiler
is older, set `CXX`.

```python
from student.calculator import StudentCalculator
atoms.calc = StudentCalculator("models/orb_r1_F32L3/best.pt")   # ASE calculator: energy (eV), forces (eV/Å)
```

The first call for each atom count compiles, which takes a few seconds; later calls reuse the compiled
graph. Use `compile=False` to skip compilation; per-call speed then drops.

### Geometry optimization with an optional OrbMol finish

```python
import os; os.environ["MLIP_TEACHER"] = "orb-v3-conservative-omol"
from student.hybrid_opt import optimize, TeacherCalculator
calc = StudentCalculator("models/orb_r1_F32L3/best.pt")
R, info = optimize(Z, R0, calc)                                            # student only
R, info = optimize(Z, R0, calc, teacher_calc=TeacherCalculator(), teacher_steps=20)
```

The second form adds an OrbMol finish. The student optimizes first. OrbMol BFGS then continues from the
student minimum, starting from the student's finite-difference Hessian.

## Performance

Evaluated on 200 held-out ChEMBL molecules that were never used in training, with OrbMol as the reference.

| | `orb_r1_F32L3` | `orb_r1_F64L3` |
|---|---|---|
| Energy + forces, 1 CPU core (EPYC 7742), 21 / 40 atoms | 1.03 / 1.81 ms | 1.76 / 3.32 ms |
| MD stable, 10 ps Langevin at 300 K / 600 K | 100% / 100% | 100% / 100% |
| Force MAE on its own MD frames | 136 meV/Å | 93 meV/Å |
| Force MAE, ChEMBL validation (unseen formulas) | 76 meV/Å | 54 meV/Å |
| Optimization, student only: median heavy-atom RMSD / energy above OrbMol minimum | 0.20 Å / 61 meV | 0.14 Å / 34 meV |
| + 10 Hessian-seeded OrbMol steps (100 molecules) | 0.071 Å / 1.1 meV | — |
| + 20 Hessian-seeded OrbMol steps | 0.036 Å / 0.0 meV | — |

The Hessian-seeded finish converges (fmax 0.02 eV/Å) for 80% of molecules within 40 OrbMol steps, median 15;
OrbMol alone needs a median of 88 steps from the RDKit geometry.

MD stability means no bond breaking or forming: a bond counts as broken beyond 1.5× the covalent-radius
sum and as formed below 1.1×. No atom collapse is allowed either. Proton transfers across intramolecular
hydrogen bonds are reported but not counted as failures (0–1% of trajectories).

## All versions

Each `models/<version>/` folder holds `best.pt` (lowest validation force error), `last.pt`, `log.jsonl`
(validation curve) and `*_summary.json` benchmarks. `manifest.json` lists settings, training data,
validation metrics and SHA-256 checksums.

| Version | Width | Role | ChEMBL force MAE (meV/Å) | Opt. RMSD / dE (student only) |
|---|---|---|---|---|
| orb_r0_F32L3 | 32 | Round 0: MAD-CORE + ChEMBL OrbMol-optimization samples | 72 | 0.23 Å / 169 meV |
| orb_r0_F64L3 | 64 | Round 0, 4 epochs; MD active-learning committee | 66 | — |
| orb_r0s1_F32L3 | 32 | Round 0, seed 1, 5 epochs; MD active-learning committee | 85 | — |
| **orb_r1_F32L3** | 32 | + MD and optimization active learning | 76 | 0.20 Å / 61 meV |
| orb_r1_F64L3 | 64 | Round 1, wider (accuracy reference) | 54 | 0.14 Å / 34 meV |

## Training data

All labels are OrbMol (`orb-v3-conservative-omol`, charge 0, spin 1) energies and forces, 3.1M structures:

- **MAD-CORE:** the molecular, organic, non-periodic subset of the MAD-CORE coreset, about 142k structures.
- **ChEMBL samples:** OrbMol optimization trajectories and thermal displacements from RDKit conformers of
  20k ChEMBL molecules, about 2.4M structures.
- **MD active learning:** student Langevin MD at 300, 600 and 1000 K on 10k molecules; frames selected by
  committee force disagreement and by trajectory failure, about 87k structures.
- **Optimization active learning:** student minima followed by 20 OrbMol BFGS steps, on 10k molecules,
  about 491k structures.

Validation is split by chemical formula. The benchmark molecules (ChEMBL seeds 49,200–49,399) never
entered training in any form.

## Limitations

- Neutral closed-shell molecules only, at most ~40 atoms, elements listed above.
- The total energy is float32, about 2 meV resolution at ~10⁴ eV. Forces are unaffected.
- At 1000 K the student frequently breaks bonds; this has not been compared against OrbMol.
- The student only approximates OrbMol, and OrbMol only approximates DFT (ωB97M-V/def2-TZVPD, the OMol25 level).
  For tight minima, use the OrbMol finish.

## License and attribution

Apache License 2.0 (see `LICENSE` and `NOTICE`). If you publish results obtained with this model, please cite
OrbMol (Orbital Materials, https://github.com/orbital-materials/orb-models) and the OMol25 dataset it was
trained on, as well as MAD-CORE (CC-BY 4.0, Materials Cloud; arXiv:2610.21771) and ChEMBL (CC-BY-SA 3.0)
for the training geometries.
