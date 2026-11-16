"""Validation error per data source and per force-magnitude bin for a checkpoint.

Usage: python eval/val_by_source.py CKPT labels/madcore labels/chembl_opt [...] [--n 3000]
Uses the same formula-based split as training (unseen compositions only).
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from student.train import load, formula_split, make_batch
from student.painn import batched_energy_forces
from student.calculator import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("data", nargs="+")
    ap.add_argument("--n", type=int, default=3000); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--fmax_filter", type=float, default=15.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m = load_model(a.ckpt)
    D = load(a.data, a.fmax_filter)
    _, va = formula_split(D)
    rng = np.random.default_rng(0)
    out = {}
    for si, nm in enumerate(D["names"]):
        ids = rng.permutation(va[D["src"][va] == si])[:a.n]
        if not len(ids):
            continue
        eE, fe, fmag = [], [], []
        for s in range(0, len(ids), 128):
            Z, R, F, b, E, n = make_batch(D, ids[s:s + 128])
            Ep, Fp = batched_energy_forces(m, Z, R, b, len(n), create_graph=False)
            eE.append(((Ep.detach() - E) / n).abs().numpy())
            fe.append((Fp.detach() - F).abs().mean(1).numpy()); fmag.append(F.norm(dim=1).numpy())
        eE, fe, fmag = np.concatenate(eE), np.concatenate(fe), np.concatenate(fmag)
        r = dict(n=int(len(ids)), E_mae_meV_atom=1e3 * eE.mean(), F_mae_meV_A=1e3 * fe.mean())
        for lo, hi in [(0, 1), (1, 3), (3, 10), (10, 1e9)]:  # |F_ref| per atom, eV/A
            s = (fmag >= lo) & (fmag < hi)
            if s.sum():
                r[f"F_mae_|F|{lo}-{hi if hi < 1e9 else 'inf'}"] = 1e3 * fe[s].mean()
        out[nm] = {k: (v if isinstance(v, int) else round(float(v), 1)) for k, v in r.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
