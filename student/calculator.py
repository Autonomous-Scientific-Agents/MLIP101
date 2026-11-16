"""Fast single-molecule inference for the PaiNN student + ASE calculator.

Energy and forces come from one compiled graph (torch.func.grad_and_value). The pair list
is rebuilt in numpy each call and padded to a multiple of PAD so compiled graphs are reused.
"""
import os
import numpy as np
import torch
import torch._dynamo
from ase.calculators.calculator import Calculator, all_changes

from student.painn import PaiNN

PAD = 32
DENSE_MAX_N = 48
os.environ.setdefault("CXX", "/usr/bin/g++-14")
os.environ.setdefault("CC", "/usr/bin/gcc-14")


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PaiNN(**ck["hparams"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class Student:
    def __init__(self, model, threads=1, compile=True):
        torch.set_num_threads(threads)
        torch._dynamo.config.cache_size_limit = 256
        # C++ kernel launcher instead of Python wrapper: ~0.17 ms less per call (~30 kernels)
        import torch._inductor.config as inductor_config
        inductor_config.cpp_wrapper = True
        self.m = model
        from torch.func import grad_and_value

        def ef(zi, pos, i, j, pm):
            g, E = grad_and_value(lambda p: model.energy_pairs(zi, p, i, j, pm))(pos)
            return E, -g
        self.ef = torch.compile(ef, dynamic=False) if compile else ef
        self._z = None
        self._cap = {}

    def __call__(self, Z, R):
        """Z: [N] atomic numbers, R: [N,3] (A). Returns energy (eV), forces [N,3] (eV/A)."""
        if self._z is None or not np.array_equal(Z, self._z):
            self._z = np.array(Z)
            self._zi = self.m.zmap[torch.as_tensor(np.asarray(Z), dtype=torch.long)]
        R = np.asarray(R, dtype=np.float32)
        d2 = ((R[:, None] - R[None]) ** 2).sum(-1)
        np.fill_diagonal(d2, np.inf)
        i, j = np.nonzero(d2 < self.m.rc ** 2)
        P, N = len(i), len(R)
        # Fixed capacity per molecule size -> one compiled graph per N, no recompiles during MD
        # as the pair count drifts. For small molecules most pairs are inside rc anyway.
        # Capacity per molecule size: start at 1.1x the first pair count (rounded to PAD) and
        # only ever grow. MD pair counts fluctuate a few %, so recompiles are rare, while the
        # padded work stays close to the real work (dense N(N-1) padding cost ~35% at 21 atoms).
        cap = self._cap.get(N, 0)
        if P > cap:
            cap = min(N * (N - 1), -(-int(P * 1.1 + 1) // PAD) * PAD); self._cap[N] = max(cap, P)
            cap = self._cap[N]
        I = np.zeros(cap, np.int64); J = np.zeros(cap, np.int64); M = np.zeros(cap, np.float32)
        I[:P], J[:P], M[:P] = i, j, 1.0
        with torch.no_grad():
            E, F = self.ef(self._zi, torch.from_numpy(R), torch.from_numpy(I), torch.from_numpy(J), torch.from_numpy(M))
        return float(E), F.numpy().astype(np.float64)


class StudentCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, path_or_model, threads=1, compile=True, **kw):
        super().__init__(**kw)
        m = load_model(path_or_model) if isinstance(path_or_model, str) else path_or_model
        self.student = Student(m, threads=threads, compile=compile)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        E, F = self.student(self.atoms.numbers, self.atoms.positions)
        self.results = dict(energy=E, free_energy=E, forces=F)
