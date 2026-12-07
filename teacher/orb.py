"""OrbMol teacher (Orbital Materials, Apache-2.0), same interface as teacher/uma.py.

Model: orb-v3-conservative-omol (OMol25, wB97M-V/def2-TZVPD), conservative forces, 6 A cutoff.
Runs in its own environment (.venv-orb, `pip install orb-models`): orb-models pins its own deps.

    T = OrbTeacher(threads=1)
    [(E, F)] = T([atoms])      # atoms.info['charge'], ['spin'] (multiplicity); default 0 / 1
"""
import numpy as np
import torch

MODELS = {
    "orb-v3-conservative-omol": "orb_v3_conservative_omol",
    "orbmol-v2": "orbmol_v2",
}


class OrbTeacher:
    def __init__(self, name="orb-v3-conservative-omol", threads=1, precision="float32-highest", compile=False):
        torch.set_num_threads(threads)
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator
        out = getattr(pretrained, MODELS[name])(device="cpu", precision=precision, compile=compile)
        model, adapter = out if isinstance(out, tuple) else (out, None)
        self.calc = ORBCalculator(model, adapter, device="cpu")
        self.name = name

    def __call__(self, atoms_list):
        res = []
        for a in atoms_list:
            a = a.copy()
            a.info.setdefault("charge", 0); a.info.setdefault("spin", 1)
            self.calc.reset()  # ASE caches results per geometry; always recompute
            a.calc = self.calc
            res.append((float(a.get_potential_energy()), np.asarray(a.get_forces(), dtype=np.float64)))
        return res
