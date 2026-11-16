"""Pack labeled chunk dirs into flat .npy arrays for memory-mapped, shared loading by all ranks.

Applies the force filter and the formula-based train/val split once.
Usage: python data/pack.py OUT_DIR labels/madcore labels/chembl_opt runs/.../md_frames.npz [--fmax 15]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from student.train import load, formula_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("data", nargs="+")
    ap.add_argument("--fmax", type=float, default=15.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load(a.data, a.fmax)
    tr, va = formula_split(D)
    is_val = np.zeros(len(D["n"]), bool); is_val[va] = True
    for k, dt in [("Z", np.int8), ("R", np.float32), ("F", np.float32), ("n", np.int32),
                  ("E", np.float64), ("off", np.int64), ("src", np.int16)]:
        np.save(os.path.join(a.out, f"{k}.npy"), D[k].astype(dt))
    np.save(os.path.join(a.out, "is_val.npy"), is_val)
    meta = dict(names=D["names"], sources=a.data, fmax=a.fmax, n_structures=int(len(D["n"])),
                n_atoms=int(len(D["Z"])), n_val=int(is_val.sum()),
                per_source={nm: int((D["src"] == i).sum()) for i, nm in enumerate(D["names"])})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
