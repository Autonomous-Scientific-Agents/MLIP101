"""Filter ChEMBL SMILES to neutral organic molecules of 6..40 atoms (incl. H), then pick a
diverse subset with MaxMin on Morgan fingerprints.

Usage: python data/chembl_seeds.py data/raw/chembl/chembl_37_chemreps.txt.gz data/pool_v2/chembl_seeds.smi 50000
"""
import gzip, sys
import multiprocessing as mp
import numpy as np

ALLOWED = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}


def check(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = rdMolStandardize.LargestFragmentChooser().choose(m)
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetAtomicNum() not in ALLOWED or a.GetIsotope()
           for a in m.GetAtoms()):
        return None
    n = m.GetNumAtoms() + sum(a.GetTotalNumHs() for a in m.GetAtoms())
    if not 6 <= n <= 40:
        return None
    return Chem.MolToSmiles(m), n


def main(inp, out, k):
    smis = []
    with gzip.open(inp, "rt") as f:
        next(f)
        for line in f:
            smis.append(line.split("\t")[1])
    with mp.Pool(64) as p:
        res = p.map(check, smis, chunksize=2000)
    uniq = {}
    for r in res:
        if r:
            uniq[r[0]] = r[1]
    smis, ns = list(uniq), np.array(list(uniq.values()))
    print(f"ChEMBL {len(res)} -> {len(smis)} unique neutral organic, 6..40 atoms; median atoms {np.median(ns)}", flush=True)

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.SimDivFilters import rdSimDivPickers
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]
    picks = rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(fps, len(fps), k, seed=0)
    with open(out, "w") as f:
        for i in picks:
            f.write(f"{smis[i]}\t{ns[i]}\n")
    sel = ns[list(picks)]
    print(f"picked {len(picks)} diverse; atoms median {np.median(sel)}, <=20: {(sel<=20).mean():.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
