"""Run UMA Langevin MD on given benchmark molecules with the same failure check as eval/md_opt.py.

Tells whether a student "topology" failure is also what the teacher does (real chemistry /
check artifact) or a student error. Reports the first atom pairs whose bond state changed.
Usage: python eval/teacher_md_check.py --ks 49021 49052 --temps 300 600 --ps 2
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(job):
    k, smi, T, ps = job
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.calculators.calculator import Calculator, all_changes
    from eval.md_opt import bonds, embed
    from teacher.factory import make_teacher
    Z, R = embed(smi, k)
    Tch = make_teacher(fixed_composition=True)

    class TC(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x = Atoms(numbers=self.atoms.numbers, positions=self.atoms.positions); x.info.update(charge=0, spin=1)
            e, f = Tch([x])[0]
            self.results = dict(energy=e, forces=f)

    at = Atoms(numbers=Z, positions=R); at.calc = TC()
    rng = np.random.default_rng(k)
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=rng)
    md = Langevin(at, 0.5 * units.fs, temperature_K=T, friction=0.01, rng=rng)
    from eval.md_opt import TopologyCheck
    B0, _ = bonds(Z, at.positions)
    chk = TopologyCheck(Z, at.positions)
    legacy, pt, step = None, None, 0
    while step < int(ps * 2000):
        md.run(20); step += 20
        if legacy is None and (bonds(Z, at.positions)[0] != B0).any():
            legacy = step / 2000
        kind, ev = chk(at.positions)
        if kind in ("collapse", "reaction"):
            md.run(40); step += 40
            kind, ev = chk(at.positions)
            if kind in ("collapse", "reaction"):
                return dict(k=k, smi=smi, T=T, failed=kind, failed_ps=step / 2000, events=ev[:6],
                            proton_transfer_ps=pt, legacy_fail_ps=legacy)
        elif kind == "proton_transfer" and pt is None:
            pt = (step / 2000, ev[:3])
    return dict(k=k, smi=smi, T=T, failed=None, failed_ps=None, events=[], proton_transfer_ps=pt, legacy_fail_ps=legacy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    ap.add_argument("--temps", type=float, nargs="+", default=[300, 600])
    ap.add_argument("--ps", type=float, default=2.0)
    ap.add_argument("--seeds", default="data/pool_v2/chembl_seeds.smi")
    a = ap.parse_args()
    smis = [l.split("\t")[0] for l in open(a.seeds)]
    jobs = [(k, smis[k], T, a.ps) for k in a.ks for T in a.temps]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(len(jobs)) as p:
        for r in p.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
