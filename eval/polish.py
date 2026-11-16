"""How many UMA steps does the student -> UMA polish need?

Per benchmark molecule: UMA-only BFGS from the RDKit geometry (reference minimum and its cost in UMA
calls), student BFGS, then UMA polish from the student minimum, plain BFGS vs BFGS seeded with the
student Hessian. Records heavy-atom RMSD and energy vs the UMA reference after every polish step.
Usage: python eval/polish.py CKPT OUT_DIR [--first 49000 --n 100 --workers 60 --max_steps 40]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_A = None


def _init(a):
    global _A
    import random, time
    _A = a; time.sleep(random.uniform(0, 60))


def one(job):
    k, smi = job
    from ase import Atoms
    from ase.optimize import BFGS
    from eval.md_opt import embed, kabsch_rmsd
    from student.calculator import StudentCalculator
    from student.hybrid_opt import TeacherCalculator, optimize
    g = embed(smi, k)
    if g is None:
        return None
    Z, R0 = g
    global _S
    if "_S" not in globals():
        _S = StudentCalculator(_A.ckpt, threads=1)
    tc = TeacherCalculator()
    ref = Atoms(numbers=Z, positions=R0); ref.calc = tc
    o = BFGS(ref, logfile=None, maxstep=0.2); conv_ref = o.run(fmax=0.01, steps=300)
    Rt, Et, ref_steps = ref.positions.copy(), ref.get_potential_energy(), o.nsteps
    heavy = Z > 1
    out = dict(k=k, smi=smi, n_atoms=len(Z), uma_only_steps=ref_steps, uma_only_conv=bool(conv_ref))
    for name, seed in (("plain", False), ("hess", True)):
        trace = []

        def cb(n, a):
            trace.append((kabsch_rmsd(a.positions[heavy], Rt[heavy]), 1e3 * (a.get_potential_energy() - Et),
                          float(np.linalg.norm(a.get_forces(), axis=1).max())))
        R, info = optimize(Z, R0, _S, teacher_calc=tc, teacher_steps=_A.max_steps, seed_hessian=seed, callback=cb)
        out[name] = dict(trace=trace, teacher_steps=info["teacher_steps"], converged=info["converged"],
                         student_steps=info["student_steps"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--seeds", default="data/pool_v2/chembl_seeds.smi")
    ap.add_argument("--first", type=int, default=49000); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=60); ap.add_argument("--max_steps", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    smis = [l.split("\t")[0] for l in open(a.seeds)][a.first:a.first + a.n]
    import multiprocessing as mp
    res = []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a,)) as p:
        for r in p.imap_unordered(one, list(enumerate(smis, a.first))):
            if r:
                res.append(r); print(f"{len(res)}/{len(smis)}", flush=True)
    with open(os.path.join(a.out, "polish.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    # summary: median RMSD / dE after k UMA polish steps (trace[0] = student minimum)
    summ = dict(ckpt=a.ckpt, n=len(res), uma_only_steps_median=float(np.median([r["uma_only_steps"] for r in res])))
    for name in ("plain", "hess"):
        rows = {}
        for kk in (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40):
            v = [r[name]["trace"][min(kk, len(r[name]["trace"]) - 1)] for r in res if r[name]["trace"]]
            rmsd, dE = np.array([x[0] for x in v]), np.array([x[1] for x in v])
            rows[kk] = dict(rmsd_med=float(np.median(rmsd)), rmsd_p90=float(np.percentile(rmsd, 90)),
                            dE_med=float(np.median(dE)), dE_p90=float(np.percentile(dE, 90)),
                            frac_ok=float(np.mean((rmsd < 0.1) & (dE < 20))))
        summ[name] = dict(by_steps=rows, steps_to_conv_median=float(np.median([r[name]["teacher_steps"] for r in res])),
                          conv_frac=float(np.mean([r[name]["converged"] for r in res])))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
