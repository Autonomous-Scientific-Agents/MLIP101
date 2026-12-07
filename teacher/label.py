"""Label geometries with UMA using a pool of single-thread workers. Resumable.

Input npz (same layout as data/pool/*.npz): Z (concat int), R (concat [*,3]), n_atoms,
  optional per-structure arrays are carried through (any key with len == n_structures).
Output: OUT_DIR/chunk_XXXXX.npz with Z, R, n_atoms, energy [eV], forces [eV/A], idx
  (row in the input) + carried-through arrays.

Usage: python teacher/label.py IN.npz OUT_DIR [--workers 32] [--chunk 256]
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_T = None


def _init():
    global _T
    from teacher.factory import make_teacher
    _T = make_teacher()


def _work(job):
    from ase import Atoms
    out_path, Z, R, n_atoms, idx, extra = job
    offs = np.concatenate([[0], np.cumsum(n_atoms)])
    E, F = np.zeros(len(n_atoms)), np.zeros((offs[-1], 3), np.float32)
    for k in range(len(n_atoms)):
        a = Atoms(numbers=Z[offs[k]:offs[k + 1]], positions=R[offs[k]:offs[k + 1]])
        a.info.update(charge=0, spin=1)
        e, f = _T([a])[0]
        E[k], F[offs[k]:offs[k + 1]] = e, f
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, Z=Z, R=R, n_atoms=n_atoms, energy=E, forces=F, idx=idx, **extra)
    os.replace(tmp, out_path)
    return len(n_atoms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    _d = np.load(a.inp, allow_pickle=False)
    d = {k: _d[k] for k in _d.files}  # materialize once (npz members are re-read on every access)
    n_atoms = d["n_atoms"]; S = len(n_atoms) if a.limit is None else min(a.limit, len(n_atoms))
    offs = np.concatenate([[0], np.cumsum(n_atoms)])
    per = [k for k in d if k not in ("Z", "R", "n_atoms") and len(d[k]) == len(n_atoms)]
    jobs = []
    for c, s in enumerate(range(0, S, a.chunk)):
        e = min(s + a.chunk, S)
        path = os.path.join(a.out_dir, f"chunk_{c:05d}.npz")
        if os.path.exists(path):
            continue
        jobs.append((path, d["Z"][offs[s]:offs[e]], d["R"][offs[s]:offs[e]], n_atoms[s:e],
                     np.arange(s, e), {k: d[k][s:e] for k in per}))
    print(f"{S} structures, {len(jobs)} chunks to do", flush=True)
    import multiprocessing as mp
    t0, done = time.time(), 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += n
            el = time.time() - t0
            print(f"labeled {done} ({done/el:.1f}/s, eta {(sum(len(j[3]) for j in jobs)-done)/(done/el)/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
