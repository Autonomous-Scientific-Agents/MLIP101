"""UMA teacher wrapper: batched energy+forces (omol head) on CPU."""
import numpy as np
import torch
from fairchem.core import pretrained_mlip, FAIRChemCalculator
from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

TEACHER = "uma-s-1p2p1"


class Teacher:
    def __init__(self, name=TEACHER, threads=1, settings="batch"):
        """settings='batch' for changing compositions (labeling, sampling many molecules).
        The default merged+compiled fast path only helps when one composition is evaluated
        repeatedly (e.g. a long MD run of a single molecule) and falls back after any change."""
        torch.set_num_threads(threads)
        self.pred = pretrained_mlip.get_predict_unit(name, device="cpu", inference_settings=settings)
        # reuse the calculator's atoms->graph conversion so settings match the ASE path exactly
        self.calc = FAIRChemCalculator(self.pred, task_name="omol")

    def __call__(self, atoms_list):
        """atoms_list: ASE Atoms with info['charge'], info['spin'] set.
        Returns list of (energy [eV], forces [N,3] eV/A) as float64 numpy."""
        datas = []
        for a in atoms_list:
            a.info.setdefault("charge", 0)
            a.info.setdefault("spin", 1)
            datas.append(self.calc.a2g(a))
        out = self.pred.predict(atomicdata_list_to_batch(datas))
        E = out["energy"].detach().double().numpy().reshape(-1)
        F = out["forces"].detach().double().numpy()
        n = np.cumsum([0] + [len(a) for a in atoms_list])
        return [(E[k], F[n[k]:n[k + 1]]) for k in range(len(atoms_list))]
