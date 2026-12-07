"""Active learning for geometry optimization.

Per seed and conformer: optimize with the student (fmax 0.01) -> UMA labels the student
minimum -> continue with UMA BFGS for up to `n_teacher` steps from there, labeling each step.
These frames sit exactly where the student's minima are wrong.

Usage: python teacher/active_opt.py OUT_DIR --main CKPT --offset 30000 --n_seeds 1000 [--workers 80]
Output chunks: Z, R, n_atoms, energy, forces, seed, kind (0 = student min, 1 = UMA step from it)
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ARGS = None


def _init(args):
    global _ARGS
    import random
    _ARGS = args
    time.sleep(random.uniform(0, 120))  # stagger UMA compiles (memory peak)


def one_seed(smi, sid, a):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms
    from ase.optimize import BFGS
    from ase.calculators.calculator import Calculator, all_changes
    from student.calculator import StudentCalculator
    from teacher.factory import make_teacher
    global _S
    if "_S" not in globals():
        _S = StudentCalculator(a.main, threads=1)
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=a.n_conf, randomSeed=int(sid), pruneRmsThresh=0.3))
    if not cids:
        return []
    AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=500)
    T = make_teacher(fixed_composition=True)
    rows = []

    class TC(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x = Atoms(numbers=self.atoms.numbers, positions=self.atoms.positions); x.info.update(charge=0, spin=1)
            e, f = T([x])[0]
            self.results = dict(energy=e, forces=f)

    for cid in cids:
        at = Atoms([x.GetAtomicNum() for x in m.GetAtoms()], positions=m.GetConformer(cid).GetPositions())
        at.calc = _S
        BFGS(at, logfile=None, maxstep=0.2).run(fmax=0.01, steps=1000)
        at.calc = TC()
        opt = BFGS(at, logfile=None, maxstep=0.1)
        k = [0]

        def rec():
            rows.append((at.numbers.copy(), at.positions.astype(np.float32).copy(), at.get_potential_energy(),
                         at.get_forces().astype(np.float32).copy(), sid, 0 if k[0] == 0 else 1))
            k[0] += 1
        opt.attach(rec, interval=1)
        opt.run(fmax=0.02, steps=a.n_teacher)
    return rows


def _work(job):
    out_path, items = job
    rows = []
    for smi, sid in items:
        try:
            rows += one_seed(smi, sid, _ARGS)
        except Exception as e:
            print(f"seed {sid} failed: {type(e).__name__}: {e}", flush=True)
    if not rows:
        np.savez(out_path, empty=np.zeros(0)); return 0
    Z, R, E, F, S, K = zip(*rows)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, Z=np.concatenate(Z), R=np.concatenate(R), n_atoms=np.array([len(z) for z in Z]),
                        energy=np.array(E), forces=np.concatenate(F), seed=np.array(S), kind=np.array(K, np.int8))
    os.replace(tmp, out_path)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--main", required=True)
    ap.add_argument("--seeds", default="data/pool_v2/chembl_seeds.smi")
    ap.add_argument("--offset", type=int, default=30000); ap.add_argument("--n_seeds", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=80); ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--n_conf", type=int, default=3); ap.add_argument("--n_teacher", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    smis = [l.split("\t")[0] for l in open(a.seeds)][a.offset:a.offset + a.n_seeds]
    jobs = []
    for s in range(0, len(smis), a.chunk):
        p = os.path.join(a.out_dir, f"chunk_{(a.offset + s) // a.chunk:05d}.npz")
        if not os.path.exists(p):
            jobs.append((p, [(smis[k], a.offset + k) for k in range(s, min(s + a.chunk, len(smis)))]))
    print(f"{len(smis)} seeds, {len(jobs)} chunks to do", flush=True)
    import multiprocessing as mp
    t0, done, frames = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += 1; frames += n; el = time.time() - t0
            print(f"chunks {done}/{len(jobs)} frames {frames} ({frames/el:.2f}/s, eta {(len(jobs)-done)*el/done/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
