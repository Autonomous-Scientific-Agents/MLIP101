"""Merge per-file MAD-CORE extracts into one pool, in coreset (fps_order) order.

Usage: python data/merge_madcore.py data/pool_v2/madcore_organic.npz data/pool_v2/madcore_*pow*.npz
"""
import sys
import numpy as np


def main(out, paths):
    parts = [dict(np.load(p)) for p in paths]
    per_mol = ["n_atoms", "fps_order", "dataset_group", "dataset_id", "n_frags"]
    M = {k: np.concatenate([p[k] for p in parts]) for k in per_mol}
    Z = [p["Z"] for p in parts]; R = [p["R"] for p in parts]
    offs = [np.concatenate([[0], np.cumsum(p["n_atoms"])]) for p in parts]
    # atoms of molecule i of part j
    mols = [(j, i) for j, p in enumerate(parts) for i in range(len(p["n_atoms"]))]
    order = np.argsort(M["fps_order"], kind="stable")
    Zo = np.concatenate([Z[j][offs[j][i]:offs[j][i + 1]] for j, i in (mols[k] for k in order)])
    Ro = np.concatenate([R[j][offs[j][i]:offs[j][i + 1]] for j, i in (mols[k] for k in order)])
    np.savez(out, Z=Zo, R=Ro, **{k: v[order] for k, v in M.items()})
    print(f"{len(order)} molecules, {len(Zo)} atoms -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
