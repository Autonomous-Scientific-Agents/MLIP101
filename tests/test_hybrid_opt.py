"""Tests for the two-stage optimizer. Use the trained F32 student; the 'teacher' is a second student
calculator so the tests run without UMA in a few seconds."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from eval.md_opt import embed
from student.calculator import StudentCalculator
from student.hybrid_opt import fd_hessian, optimize

CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs/r3_F32L3/best.pt")
pytestmark = pytest.mark.skipif(not os.path.exists(CKPT), reason="trained checkpoint not available")


@pytest.fixture(scope="module")
def calc():
    return StudentCalculator(CKPT, threads=1, compile=False)


@pytest.fixture(scope="module")
def mol():
    return embed("CC(=O)Oc1ccccc1C(=O)O", 0)  # aspirin, 21 atoms


def test_student_only_converges(calc, mol):
    Z, R0 = mol
    R, info = optimize(Z, R0, calc)
    assert info["converged"] and info["teacher_steps"] == 0
    assert np.linalg.norm(calc.student(Z, R)[1], axis=1).max() < 0.01 + 1e-6


def test_fd_hessian_matches_energy_curvature(calc, mol):
    Z, R0 = mol
    R, _ = optimize(Z, R0, calc)
    H = fd_hessian(calc.student, Z, R, floor=-np.inf)  # unfloored: the true finite-difference Hessian
    assert np.allclose(H, H.T)
    v = np.random.default_rng(0).normal(size=R.shape); v /= np.linalg.norm(v)
    h = 5e-2  # energies are float32 at ~1e4 eV: a smaller step drowns the curvature in rounding
    E = lambda x: calc.student(Z, R + x * v)[0]
    curv = (E(h) - 2 * E(0) + E(-h)) / h ** 2
    assert abs(v.ravel() @ H @ v.ravel() - curv) < 0.08 * max(1.0, abs(curv))
    Hf = fd_hessian(calc.student, Z, R)  # floored: positive definite for BFGS
    assert np.linalg.eigvalsh(Hf).min() >= 0.5 - 1e-9


def test_seeded_polish_is_fast_near_minimum(calc, mol):
    # teacher == student: starting at its own minimum, the seeded polish must finish almost immediately
    Z, R0 = mol
    teacher = StudentCalculator(CKPT, threads=1, compile=False)
    R, info = optimize(Z, R0, calc, teacher_calc=teacher, fmax_teacher=0.02, teacher_steps=20)
    assert info["converged"] and info["teacher_steps"] <= 2
