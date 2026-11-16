"""Physics sanity tests for the student: conservative forces, invariance, batched==single."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from student.painn import PaiNN, batched_energy_forces
from student.calculator import Student

torch.manual_seed(0)
Z = np.array([6, 6, 8, 1, 1, 1, 1, 1, 1, 7, 1, 1])
R = np.random.default_rng(0).normal(0, 1.2, (len(Z), 3))


def model():
    m = PaiNN(F=32, n_layers=2, n_rbf=8, rc=4.0).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_forces_are_negative_gradient():
    s = Student(model(), compile=False)
    E0, F = s(Z, R)
    h, num = 1e-3, np.zeros_like(R)
    for a in range(len(Z)):
        for c in range(3):
            Rp, Rm = R.copy(), R.copy(); Rp[a, c] += h; Rm[a, c] -= h
            num[a, c] = -(s(Z, Rp)[0] - s(Z, Rm)[0]) / (2 * h)
    assert np.abs(num - F).max() < 2e-2 * max(1.0, np.abs(F).max())


def test_rotation_translation_invariance():
    s = Student(model(), compile=False)
    E0, F0 = s(Z, R)
    Q = Rotation.random(random_state=1).as_matrix()
    E1, F1 = s(Z, R @ Q.T + np.array([3.0, -2.0, 1.0]))
    assert abs(E0 - E1) < 1e-4
    assert np.abs(F0 @ Q.T - F1).max() < 1e-4


def test_compiled_matches_eager_and_batched():
    m = model()
    E0, F0 = Student(m, compile=False)(Z, R)
    E1, F1 = Student(m, compile=True)(Z, R)
    assert abs(E0 - E1) < 1e-3 and np.abs(F0 - F1).max() < 1e-3
    # batched training path: two copies of the molecule
    pos = torch.tensor(np.concatenate([R, R + 50.0]), dtype=torch.float32)
    b = torch.tensor([0] * len(Z) + [1] * len(Z))
    E, F = batched_energy_forces(m, torch.tensor(np.concatenate([Z, Z])), pos, b, 2, create_graph=False)
    assert abs(E[0].item() - E0) < 1e-3 and abs(E[1].item() - E0) < 1e-3
    assert np.abs(F[:len(Z)].numpy() - F0).max() < 1e-3
