"""Extract neutral closed-shell organic molecules from MAD-CORE extxyz.gz files.

Usage: python data/extract_madcore.py OUT.npz FILE.extxyz.gz
Output npz: Z (concat), R (concat), n_atoms, fps_order, dataset_group, dataset_id, n_frags
"""
import gzip, re, sys
import numpy as np

ALLOWED = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
MAXN = 40
KV = re.compile(r'(\w+)=("[^"]*"|\S+)')


COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}


def geom_ok(Z, R):
    """Geometry sanity for relabeling: no near-overlapping atoms. Returns (ok, n_fragments).
    Charge/spin of the source is irrelevant: the teacher relabels as a neutral singlet."""
    from scipy.sparse.csgraph import connected_components
    d = np.linalg.norm(R[:, None] - R[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    if d.min() < 0.5:
        return False, 0
    rc = np.array([COV[int(z)] for z in Z])
    bonded = d < 1.25 * (rc[:, None] + rc[None])
    return True, connected_components(bonded, directed=False)[0]


def neutral_ok(Z, R):
    """True if RDKit can assign bonds for a neutral molecule. Returns (ok, n_fragments)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
    RDLogger.DisableLog("rdApp.*")
    xyz = f"{len(Z)}\n\n" + "\n".join(
        f"{Chem.GetPeriodicTable().GetElementSymbol(int(z))} {x:.6f} {y:.6f} {w:.6f}" for z, (x, y, w) in zip(Z, R))
    try:
        m = Chem.MolFromXYZBlock(xyz)
        rdDetermineBonds.DetermineBonds(m, charge=0)
        if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
            return False, 0
        return True, len(Chem.GetMolFrags(m))
    except Exception:
        return False, 0


def main(out, path):
    Zs, Rs, ns, fps, grp, did, nfr = [], [], [], [], [], [], []
    seen = kept = 0
    with gzip.open(path, "rt") as f:
        while True:
            line = f.readline()
            if not line:
                break
            n = int(line)
            hdr = f.readline()
            seen += 1
            if 'pbc="F F F"' not in hdr or n > MAXN or n < 3:
                for _ in range(n):
                    f.readline()
                continue
            lines = [f.readline().split() for _ in range(n)]
            if any(l[0] not in ALLOWED for l in lines):
                continue
            Z = np.array([ALLOWED[l[0]] for l in lines], np.int8)
            if Z.sum() % 2:  # odd electrons when neutral -> radical or singly-charged ion
                continue
            R = np.array([[float(x) for x in l[1:4]] for l in lines], np.float32)
            ok, nf = geom_ok(Z, R)
            if not ok:
                continue
            kv = dict((k, v.strip('"')) for k, v in KV.findall(hdr))
            Zs.append(Z); Rs.append(R); ns.append(n); nfr.append(nf)
            fps.append(int(kv["fps_order"])); grp.append(kv["dataset_group"]); did.append(kv["dataset_id"])
            kept += 1
    np.savez_compressed(out, Z=np.concatenate(Zs) if Zs else np.zeros(0, np.int8),
                        R=np.concatenate(Rs) if Rs else np.zeros((0, 3), np.float32),
                        n_atoms=np.array(ns, np.int32), fps_order=np.array(fps, np.int64),
                        dataset_group=np.array(grp), dataset_id=np.array(did), n_frags=np.array(nfr, np.int16))
    print(f"{path}: seen {seen}, kept {kept}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
