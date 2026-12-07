"""Active learning: student MD -> committee disagreement -> UMA labels on selected frames.

Per (seed, T): run Langevin MD with the main student; every `check` steps evaluate the
committee (other students) on the current frame and record force disagreement. Keep the
top-k most-disagreeing frames, plus the failure frame if the trajectory breaks (bond-topology
change or collapse). Then label kept frames with UMA (fixed composition -> fast path).

Usage: python teacher/active.py OUT_DIR --main CKPT --committee CKPT [CKPT ...]
        --seeds data/pool_v2/chembl_seeds.smi --offset 20000 --n_seeds 1000 [--workers 80]
Output chunks: Z, R, n_atoms, energy, forces, seed, temp, disagreement, failed (bool), step
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPS = [300.0, 600.0, 1000.0]
_ARGS = None


def _init(args):
    global _ARGS
    import random
    _ARGS = args
    time.sleep(random.uniform(0, 120))  # stagger UMA compiles (memory peak)


def run_one(smi, sid, T, a):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from eval.md_opt import bonds
    from student.calculator import StudentCalculator, Student, load_model
    rng = np.random.default_rng(sid * 7 + int(T))
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    if AllChem.EmbedMolecule(m, randomSeed=int(sid)) != 0:
        return []
    AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    Z = np.array([x.GetAtomicNum() for x in m.GetAtoms()])
    at = Atoms(numbers=Z, positions=m.GetConformer().GetPositions())
    global _MAIN, _COMM
    if "_MAIN" not in globals():
        _MAIN = StudentCalculator(a.main, threads=1)
        _COMM = [Student(load_model(c), threads=1, compile=False) for c in a.committee]
    at.calc = _MAIN
    MaxwellBoltzmannDistribution(at, temperature_K=T, rng=rng)
    md = Langevin(at, 0.5 * units.fs, temperature_K=T, friction=0.01, rng=rng)
    B0, _ = bonds(Z, at.positions)
    cand, failed, step = [], False, 0
    n_steps = int(a.md_ps * 2000)
    while step < n_steps:
        md.run(a.check); step += a.check
        R = at.positions.copy()
        B, dmin = bonds(Z, R)
        if dmin < 0.6 or not np.isfinite(R).all() or (B != B0).any():
            # keep the frame where it broke and stop
            cand.append((np.inf, R, step)); failed = True
            break
        F0 = at.get_forces()
        Fs = [F0] + [c(Z, R)[1] for c in _COMM]
        dis = float(np.sqrt(np.var(np.stack(Fs), axis=0).sum(-1)).max())  # max per-atom force std
        cand.append((dis, R, step))
    # selection: failure frame + top-k by disagreement (+ the last frame for coverage)
    cand.sort(key=lambda x: -x[0])
    keep = cand[:a.top_k]
    if not failed and cand:
        keep.append(max(cand, key=lambda x: x[2]))
    return [(Z, R, T, d, failed and np.isinf(d), s) for d, R, s in keep]


def _work(job):
    out_path, items = job
    a = _ARGS
    from ase import Atoms
    from teacher.factory import make_teacher
    rows = []
    for smi, sid, T in items:
        try:
            sel = run_one(smi, sid, T, a)
            if not sel:
                continue
            Tch = make_teacher(fixed_composition=True)  # fixed composition per trajectory
            for Z, R, temp, dis, fail, step in sel:
                x = Atoms(numbers=Z, positions=R); x.info.update(charge=0, spin=1)
                e, f = Tch([x])[0]
                rows.append((Z, R.astype(np.float32), e, f.astype(np.float32), sid, temp,
                             dis if np.isfinite(dis) else -1.0, fail, step))
        except Exception as e:
            print(f"seed {sid} T {T} failed: {type(e).__name__}: {e}", flush=True)
    if not rows:
        np.savez(out_path, empty=np.zeros(0)); return 0
    Z, R, E, F, S, T, D, FL, ST = zip(*rows)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, Z=np.concatenate(Z), R=np.concatenate(R), n_atoms=np.array([len(z) for z in Z]),
                        energy=np.array(E), forces=np.concatenate(F), seed=np.array(S), temp=np.array(T, np.float32),
                        disagreement=np.array(D, np.float32), failed=np.array(FL), step=np.array(ST))
    os.replace(tmp, out_path)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--main", required=True)
    ap.add_argument("--committee", nargs="+", required=True)
    ap.add_argument("--seeds", default="data/pool_v2/chembl_seeds.smi")
    ap.add_argument("--offset", type=int, default=20000); ap.add_argument("--n_seeds", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=80); ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--md_ps", type=float, default=20.0); ap.add_argument("--check", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    smis = [l.split("\t")[0] for l in open(a.seeds)][a.offset:a.offset + a.n_seeds]
    items = [(s, a.offset + k, TEMPS[(a.offset + k) % len(TEMPS)]) for k, s in enumerate(smis)]
    jobs = []
    for c, s in enumerate(range(0, len(items), a.chunk)):
        p = os.path.join(a.out_dir, f"chunk_{(a.offset + s) // a.chunk:05d}.npz")
        if not os.path.exists(p):
            jobs.append((p, items[s:s + a.chunk]))
    print(f"{len(items)} trajectories, {len(jobs)} chunks to do", flush=True)
    import multiprocessing as mp
    t0, done, frames = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += 1; frames += n; el = time.time() - t0
            print(f"chunks {done}/{len(jobs)} frames {frames} ({frames/el:.2f}/s, eta {(len(jobs)-done)*el/done/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
