"""Two-stage geometry optimization: fast student BFGS, then an optional short UMA "polish".

The student gets close (median ~0.18 A heavy-atom RMSD, ~70 meV above the UMA minimum); a few
UMA BFGS steps from there finish the job. The polish BFGS can be seeded with the student's
finite-difference Hessian, which is cheap (6N student calls) and accurate enough to cut the
number of expensive UMA steps.

    from student.hybrid_opt import optimize, TeacherCalculator
    R, info = optimize(Z, R0, student_calc, teacher_calc=TeacherCalculator())
"""
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS


class TeacherCalculator(Calculator):
    """ASE wrapper for the teacher (MLIP_TEACHER, default UMA; neutral singlet). One instance per composition is fastest for UMA."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, name=None, charge=0, spin=1, **kw):
        super().__init__(**kw)
        from teacher.factory import make_teacher
        self.T = make_teacher(fixed_composition=True, name=name)  # MLIP_TEACHER if name is None
        self.charge, self.spin = charge, spin

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = Atoms(numbers=self.atoms.numbers, positions=self.atoms.positions)
        x.info.update(charge=self.charge, spin=self.spin)
        e, f = self.T([x])[0]
        self.results = dict(energy=e, forces=f)


def fd_hessian(student, Z, R, h=0.005, floor=0.5):
    """Central-difference Hessian (eV/A^2) from student forces; symmetrized. student(Z, R) -> (E, F)."""
    n = 3 * len(Z); H = np.empty((n, n)); R = np.asarray(R, float)
    for k in range(n):
        Rp = R.copy(); Rp.flat[k] += h
        Rm = R.copy(); Rm.flat[k] -= h
        H[k] = -(student(Z, Rp)[1] - student(Z, Rm)[1]).ravel() / (2 * h)
    H = 0.5 * (H + H.T)
    # BFGS needs a positive-definite start: floor eigenvalues (removes translation/rotation zeros too)
    w, V = np.linalg.eigh(H)
    return (V * np.clip(w, floor, None)) @ V.T


def optimize(Z, R0, student_calc, teacher_calc=None, fmax_student=0.01, fmax_teacher=0.02,
             teacher_steps=50, seed_hessian=True, callback=None):
    """Returns (R, info). info: student_steps, teacher_steps, converged."""
    a = Atoms(numbers=Z, positions=R0); a.calc = student_calc
    o = BFGS(a, logfile=None, maxstep=0.2); conv = o.run(fmax=fmax_student, steps=1000)
    info = dict(student_steps=o.nsteps, student_converged=bool(conv), teacher_steps=0)
    if teacher_calc is None:
        info["converged"] = bool(conv); return a.positions.copy(), info
    H = fd_hessian(student_calc.student, a.numbers, a.positions) if seed_hessian else None
    a.calc = teacher_calc
    o = BFGS(a, logfile=None, maxstep=0.1)
    if H is not None:
        o.H0 = H.copy()  # ASE builds its BFGS state from H0 on the first step
    if callback is not None:
        o.attach(lambda: callback(o.nsteps, a), interval=1)
    conv = o.run(fmax=fmax_teacher, steps=teacher_steps)
    info.update(teacher_steps=o.nsteps, converged=bool(conv))
    return a.positions.copy(), info
