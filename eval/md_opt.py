"""Use-case benchmark: geometry optimization and MD stability of the student vs UMA.

Usage:
  python eval/md_opt.py CKPT OUT_DIR [--seeds data/pool_v2/chembl_seeds.smi --first 49000 --n 200]
         [--md_ps 20] [--temps 300 600] [--workers 64]

Outputs OUT_DIR/{opt.jsonl, md.jsonl, md_frames.npz, summary.json}.
md_frames.npz holds UMA-labeled frames sampled along student trajectories (active-learning data).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}


def bonds(Z, R, f=1.25):
    rc = np.array([COV[int(z)] for z in Z])
    d = np.linalg.norm(R[:, None] - R[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d < f * (rc[:, None] + rc[None]), d.min()


class TopologyCheck:
    """Reaction detector with hysteresis, robust to thermal vibration.

    Heavy-atom bonds: an initially bonded pair (d < 1.25 sum(r_cov)) breaks only beyond 1.5 sum(r_cov);
    an initially unbonded pair forms only below 1.1 sum(r_cov). Hydrogens are assigned to their nearest
    heavy atom: a change of owner is a proton transfer (reported separately, not a failure, since UMA
    does it too for strong intramolecular H-bonds); an H farther than 1.5 sum(r_cov) from every heavy
    atom is dissociated; H-H closer than 1.1 sum(r_cov) is H2 formation. Both of those are failures.
    """

    def __init__(self, Z, R):
        self.Z = np.asarray(Z); self.h = self.Z == 1; self.hv = ~self.h
        r = np.array([COV[int(z)] for z in self.Z]); self.s = r[:, None] + r[None]
        d = self._d(R)
        hv = np.nonzero(self.hv)[0]
        self.B0 = (d < 1.25 * self.s)[np.ix_(hv, hv)]
        self.owner0 = self._owner(d)

    @staticmethod
    def _d(R):
        d = np.linalg.norm(R[:, None] - R[None], axis=-1); np.fill_diagonal(d, np.inf); return d

    def _owner(self, d):
        return np.nonzero(self.hv)[0][np.argmin(d[np.ix_(self.h, self.hv)], axis=1)] if self.h.any() else np.zeros(0, int)

    def __call__(self, R):
        """Returns (kind, details): kind in None, 'collapse', 'reaction', 'proton_transfer'."""
        if not np.isfinite(R).all():
            return "collapse", ["non-finite"]
        d = self._d(R)
        if d.min() < 0.6:
            return "collapse", [f"dmin {d.min():.2f}"]
        Z, hv, h = self.Z, np.nonzero(self.hv)[0], np.nonzero(self.h)[0]
        dh, sh = d[np.ix_(hv, hv)], self.s[np.ix_(hv, hv)]
        broken = np.triu(self.B0 & (dh > 1.5 * sh)); formed = np.triu(~self.B0 & (dh < 1.1 * sh))
        ev = [f"{Z[hv[a]]}-{Z[hv[b]]} {'broken' if broken[a, b] else 'formed'} {dh[a, b]:.2f}"
              for a, b in zip(*np.nonzero(broken | formed))]
        if len(h):
            dHX = d[np.ix_(h, hv)]; far = dHX.min(1) > 1.5 * self.s[np.ix_(h, hv)][np.arange(len(h)), dHX.argmin(1)]
            ev += [f"H{h[a]} dissociated {dHX[a].min():.2f}" for a in np.nonzero(far)[0]]
            dHH = d[np.ix_(h, h)]; hh = np.triu(dHH < 1.1 * 0.62)
            ev += [f"H-H formed {dHH[a, b]:.2f}" for a, b in zip(*np.nonzero(hh))]
        if ev:
            return "reaction", ev
        own = self._owner(d)
        moved = np.nonzero(own != self.owner0)[0]
        if len(moved):
            return "proton_transfer", [f"H{h[a]} {Z[self.owner0[a]]}->{Z[own[a]]}" for a in moved]
        return None, []


def kabsch_rmsd(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((A @ Rm - B) ** 2).sum(1).mean()))


def embed(smi, seed):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    if AllChem.EmbedMolecule(m, randomSeed=seed) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    return np.array([a.GetAtomicNum() for a in m.GetAtoms()]), m.GetConformer().GetPositions()


# ------------------------------------------------------------------ workers
_S = _T = None


def _init_student(ckpt):
    global _S
    from student.calculator import StudentCalculator
    _S = ckpt  # calculator built lazily per process (compile happens on first call)


def _student_calc():
    global _S
    if isinstance(_S, str):
        from student.calculator import StudentCalculator
        _S = StudentCalculator(_S, threads=1)
    return _S


def _init_teacher():
    global _T
    from teacher.uma import Teacher
    _T = Teacher(threads=1)


def _teacher_ef(Z, R):
    from ase import Atoms
    a = Atoms(numbers=Z, positions=R); a.info.update(charge=0, spin=1)
    return _T([a])[0]


def _optimize(Z, R, calc, fmax=0.01, steps=1000):
    from ase import Atoms
    from ase.optimize import BFGS
    a = Atoms(numbers=Z, positions=R); a.calc = calc
    opt = BFGS(a, logfile=None, maxstep=0.2)
    t = time.perf_counter(); conv = opt.run(fmax=fmax, steps=steps)
    return a.positions.copy(), bool(conv), opt.nsteps, time.perf_counter() - t


def job_student_opt(args):
    k, smi = args
    g = embed(smi, k)
    if g is None:
        return None
    Z, R0 = g
    R, conv, n, dt = _optimize(Z, R0, _student_calc())
    return dict(k=k, smi=smi, n_atoms=len(Z), Z=Z.tolist(), R0=R0.tolist(), R_student=R.tolist(),
                student_conv=conv, student_steps=n, student_ms_per_step=1e3 * dt / max(n, 1))


def job_teacher_opt(rec):
    from ase.calculators.calculator import Calculator, all_changes
    from teacher.uma import Teacher
    T = Teacher(threads=1, settings="multigpu")  # fixed composition -> fast path

    class TC(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            from ase import Atoms
            x = Atoms(numbers=self.atoms.numbers, positions=self.atoms.positions); x.info.update(charge=0, spin=1)
            e, f = T([x])[0]
            self.results = dict(energy=e, forces=f)
    Z, R0, Rs = np.array(rec["Z"]), np.array(rec["R0"]), np.array(rec["R_student"])
    Rt, conv, n, _ = _optimize(Z, R0, TC(), steps=300)
    from ase import Atoms
    def tef(R):
        x = Atoms(numbers=Z, positions=R); x.info.update(charge=0, spin=1); return T([x])[0]
    Et, Ft = tef(Rt)
    Es, Fs = tef(Rs)  # teacher at the student minimum
    heavy = Z > 1
    same_topo = bool((bonds(Z, Rs)[0] == bonds(Z, Rt)[0]).all())
    out = {k: v for k, v in rec.items() if k not in ("Z", "R0", "R_student")}
    out.update(teacher_conv=conv, teacher_steps=n,
               rmsd_all=kabsch_rmsd(Rs, Rt), rmsd_heavy=kabsch_rmsd(Rs[heavy], Rt[heavy]),
               dE_teacher_at_student_min_meV=1e3 * (Es - Et),
               teacher_fmax_at_student_min=float(np.linalg.norm(Fs, axis=1).max()), same_topology=same_topo)
    return out


def job_student_md(args):
    k, smi, T, ps, n_frames = args
    from ase import Atoms, units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    g = embed(smi, k)
    if g is None:
        return None, None
    Z, R0 = g
    a = Atoms(numbers=Z, positions=R0); a.calc = _student_calc()
    rng = np.random.default_rng(k)
    MaxwellBoltzmannDistribution(a, temperature_K=T, rng=rng)
    md = Langevin(a, 0.5 * units.fs, temperature_K=T, friction=0.01, rng=rng)
    B0, _ = bonds(Z, R0)
    chk = TopologyCheck(Z, R0)
    n_steps = int(ps * 2000); check = 20
    keep_every = max(check, n_steps // n_frames // check * check)
    frames, fail, step, t0 = [], None, 0, time.perf_counter()
    legacy_ps, pt_ps, events = None, None, []
    while step < n_steps:
        md.run(check); step += check
        if legacy_ps is None and (bonds(Z, a.positions)[0] != B0).any():
            legacy_ps = step / 2000  # old single-threshold check, kept for comparison only
        kind, ev = chk(a.positions)
        if kind in ("collapse", "reaction"):
            # must persist over a short window (ignore a single vibrational overshoot)
            md.run(40); step += 40
            kind2, ev2 = chk(a.positions)
            if kind2 in ("collapse", "reaction"):
                fail, events = kind2, ev2; break
        elif kind == "proton_transfer" and pt_ps is None:
            pt_ps, events = step / 2000, ev
        if step % keep_every == 0:
            frames.append(a.positions.copy())
    dt = time.perf_counter() - t0
    if fail:
        frames.append(a.positions.copy())  # failure frame: most valuable for active learning
    res = dict(k=k, smi=smi, T=T, n_atoms=len(Z), steps=step, ps=step / 2000, failed=fail,
               events=events[:6], proton_transfer_ps=pt_ps, legacy_fail_ps=legacy_ps,
               ms_per_step=1e3 * dt / step)
    return res, (Z, frames)


def job_teacher_frames(args):
    Z, frames, student_ckpt_free = args
    out = []
    for R in frames:
        e, f = _teacher_ef(Z, R)
        out.append((Z, R.astype(np.float32), e, f.astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--seeds", default="data/pool_v2/chembl_seeds.smi")
    ap.add_argument("--first", type=int, default=49000); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--md_ps", type=float, default=20.0); ap.add_argument("--temps", type=float, nargs="+", default=[300, 600])
    ap.add_argument("--frames_per_traj", type=int, default=5)
    ap.add_argument("--workers", type=int, default=64); ap.add_argument("--teacher_workers", type=int, default=24)
    ap.add_argument("--skip_teacher", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    smis = [l.split("\t")[0] for l in open(a.seeds)][a.first:a.first + a.n]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(a.workers, initializer=_init_student, initargs=(a.ckpt,)) as pool:
        opt_s = [r for r in pool.map(job_student_opt, list(enumerate(smis, a.first)), chunksize=1) if r]
        print(f"student opt done ({time.time()-t0:.0f}s)", flush=True)
        jobs = [(k, s, T, a.md_ps, a.frames_per_traj) for k, s in enumerate(smis, a.first) for T in a.temps]
        md = [r for r in pool.map(job_student_md, jobs, chunksize=1) if r[0]]
        print(f"student MD done ({time.time()-t0:.0f}s)", flush=True)
    md_res = [r for r, _ in md]
    with open(os.path.join(a.out, "md.jsonl"), "w") as f:
        for r in md_res:
            f.write(json.dumps(r) + "\n")
    summ = dict(ckpt=a.ckpt, n_mols=len(smis))
    for T in a.temps:
        rr = [r for r in md_res if r["T"] == T]
        summ[f"md_{int(T)}K"] = dict(n=len(rr), stable_frac=float(np.mean([r["failed"] is None for r in rr])),
                                     mean_ps_before_fail=float(np.mean([r["ps"] for r in rr])),
                                     fail_kinds={k: sum(r["failed"] == k for r in rr) for k in ("collapse", "reaction")},
                                     proton_transfer_frac=float(np.mean([r["proton_transfer_ps"] is not None for r in rr])),
                                     legacy_stable_frac=float(np.mean([r["legacy_fail_ps"] is None for r in rr])),
                                     ms_per_step_median=float(np.median([r["ms_per_step"] for r in rr])))
    summ["student_opt"] = dict(conv_frac=float(np.mean([r["student_conv"] for r in opt_s])),
                               steps_median=float(np.median([r["student_steps"] for r in opt_s])),
                               ms_per_step_median=float(np.median([r["student_ms_per_step"] for r in opt_s])))
    if not a.skip_teacher:
        with ctx.Pool(a.teacher_workers, initializer=_init_teacher) as pool:
            opt = pool.map(job_teacher_opt, opt_s, chunksize=1)
            print(f"teacher opt done ({time.time()-t0:.0f}s)", flush=True)
            fr = pool.map(job_teacher_frames, [(Z, F, None) for _, (Z, F) in md if F], chunksize=1)
        with open(os.path.join(a.out, "opt.jsonl"), "w") as f:
            for r in opt:
                f.write(json.dumps(r) + "\n")
        flat = [x for L in fr for x in L]
        Zc = np.concatenate([x[0] for x in flat]); Rc = np.concatenate([x[1] for x in flat])
        n_at = np.array([len(x[0]) for x in flat]); Ec = np.array([x[2] for x in flat]); Fc = np.concatenate([x[3] for x in flat])
        np.savez_compressed(os.path.join(a.out, "md_frames.npz"), Z=Zc, R=Rc, n_atoms=n_at, energy=Ec, forces=Fc)
        # student force error on its own trajectory frames
        from student.calculator import StudentCalculator
        S = StudentCalculator(a.ckpt, threads=8, compile=False).student
        offs = np.concatenate([[0], np.cumsum(n_at)]); errs = []
        for i in range(len(n_at)):
            _, Fs = S(Zc[offs[i]:offs[i + 1]], Rc[offs[i]:offs[i + 1]])
            errs.append(np.abs(Fs - Fc[offs[i]:offs[i + 1]]).mean())
        summ["force_mae_on_student_md_frames_meV_A"] = 1e3 * float(np.mean(errs))
        summ["opt_vs_teacher"] = dict(
            rmsd_heavy_median=float(np.median([r["rmsd_heavy"] for r in opt])),
            rmsd_heavy_p90=float(np.percentile([r["rmsd_heavy"] for r in opt], 90)),
            dE_at_student_min_meV_median=float(np.median([r["dE_teacher_at_student_min_meV"] for r in opt])),
            dE_at_student_min_meV_p90=float(np.percentile([r["dE_teacher_at_student_min_meV"] for r in opt], 90)),
            same_topology_frac=float(np.mean([r["same_topology"] for r in opt])),
            teacher_fmax_at_student_min_median=float(np.median([r["teacher_fmax_at_student_min"] for r in opt])))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
