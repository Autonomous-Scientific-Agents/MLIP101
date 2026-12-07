"""Teacher-driven sampling from SMILES seeds: optimization path + Langevin MD + displacements.
Every recorded frame carries UMA energy/forces (computed along the way). Resumable chunks.

Usage: python teacher/sample.py SEEDS.smi OUT_DIR [--workers 36] [--n_seeds 10000]
Output chunk npz: Z, R, n_atoms, energy, forces, seed (int), kind (0=opt,1=md,2=disp), temp
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_T = None
TEMPS = [300, 500, 800, 1200]


def _init():
    # teacher is created per seed (fast path needs a fixed composition).
    # Stagger worker start: simultaneous first-time UMA compiles peak at ~4 GB/worker and
    # 56-80 workers starting together nearly exhausted the 250 GB node.
    import random, time
    time.sleep(random.uniform(0, 180))


class _Calc:
    """Minimal ASE calculator around a teacher instance."""
    def __new__(cls, teacher=None):
        T = teacher
        from ase.calculators.calculator import Calculator, all_changes

        class C(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                a = self.atoms.copy(); a.info.update(charge=0, spin=1)
                e, f = (T or _T)([a])[0]
                self.results = dict(energy=e, forces=f)
        return C()


def sample_seed(smi, seed, n_conf=3, n_opt=40, n_disp=15):
    """Label-efficient: every teacher call becomes a training frame.
    Per conformer: teacher optimization path (all steps) + displacements around the minimum.
    MD-distributed frames come later from student-driven active learning."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms
    from ase.optimize import BFGS
    rng = np.random.default_rng(seed)
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=n_conf, randomSeed=int(seed), pruneRmsThresh=0.3))
    if not cids:
        return []
    AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=200)
    # fixed composition for this seed -> UMA merged+compiled fast path (~2x faster per call;
    # re-setup is ~7 s once the inductor cache is warm)
    from teacher.factory import make_teacher
    T = make_teacher(fixed_composition=True)
    frames = []
    for cid in cids:
        a = Atoms([x.GetAtomicNum() for x in m.GetAtoms()], positions=m.GetConformer(cid).GetPositions())
        a.calc = _Calc(T)

        def rec(kind, temp=0.0):
            frames.append((a.numbers.copy(), a.positions.astype(np.float32).copy(),
                           a.get_potential_energy(), a.get_forces().astype(np.float32).copy(), kind, temp))

        # 1) optimization path: every step (forces already computed by BFGS, recording is free)
        opt = BFGS(a, logfile=None, maxstep=0.2)
        opt.attach(lambda: rec(0), interval=1)
        opt.run(fmax=0.02, steps=n_opt)
        x_min = a.positions.copy()

        # 2) displacements around the minimum; sigma spans near-harmonic to ~1000 K-like distortions
        for _ in range(n_disp):
            a.positions = x_min + rng.normal(0, rng.uniform(0.01, 0.08), x_min.shape)
            rec(2)
    return frames


def _work(job):
    out_path, items = job
    allf, seeds = [], []
    for smi, sid in items:
        try:
            fr = sample_seed(smi, sid)
        except Exception as e:  # keep going; a bad seed must not kill the chunk
            print(f"seed {sid} failed: {type(e).__name__}: {e}", flush=True)
            fr = []
        allf += fr; seeds += [sid] * len(fr)
    if not allf:
        np.savez(out_path, empty=np.zeros(0)); return 0
    Z, R, E, F, K, T = zip(*allf)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, Z=np.concatenate(Z), R=np.concatenate(R), n_atoms=np.array([len(z) for z in Z]),
                        energy=np.array(E), forces=np.concatenate(F), seed=np.array(seeds),
                        kind=np.array(K, np.int8), temp=np.array(T, np.float32))
    os.replace(tmp, out_path)
    return len(allf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds"); ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=36); ap.add_argument("--n_seeds", type=int, default=10000)
    ap.add_argument("--chunk", type=int, default=10); ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    smis = [l.split("\t")[0] for l in open(a.seeds)][a.offset:a.offset + a.n_seeds]
    jobs = []
    for c, s in enumerate(range(0, len(smis), a.chunk)):
        p = os.path.join(a.out_dir, f"chunk_{(a.offset + s) // a.chunk:05d}.npz")
        if not os.path.exists(p):
            jobs.append((p, [(smis[k], a.offset + k) for k in range(s, min(s + a.chunk, len(smis)))]))
    print(f"{len(smis)} seeds, {len(jobs)} chunks to do", flush=True)
    import multiprocessing as mp
    t0, done, frames = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += 1; frames += n; el = time.time() - t0
            print(f"chunks {done}/{len(jobs)} frames {frames} ({frames/el:.1f}/s, eta {(len(jobs)-done)*el/done/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
