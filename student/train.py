"""Distill UMA labels into the PaiNN student on CPU.

Usage: python student/train.py --data labels/madcore [labels/other ...] --out runs/NAME
"""
import argparse, glob, hashlib, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from student.painn import PaiNN, ELEMENTS, batched_energy_forces


def load(dirs, fmax_filter=None):
    """Load labeled chunks. Drops structures whose max |F| component exceeds fmax_filter (eV/A)."""
    Z, R, F, n, E, src = [], [], [], [], [], []
    for si, d in enumerate(dirs):
        files = [d] if d.endswith(".npz") else sorted(glob.glob(os.path.join(d, "chunk_*.npz")))
        for p in files:
            c = np.load(p)
            if "n_atoms" not in c.files:
                continue
            Z.append(c["Z"].astype(np.int64)); R.append(c["R"].astype(np.float32))
            F.append(c["forces"].astype(np.float32)); n.append(c["n_atoms"]); E.append(c["energy"])
            src.append(np.full(len(c["n_atoms"]), si, np.int16))
    n = np.concatenate(n); Z = np.concatenate(Z); R = np.concatenate(R); F = np.concatenate(F); E = np.concatenate(E)
    src = np.concatenate(src)
    off = np.concatenate([[0], np.cumsum(n)])
    if fmax_filter:
        fm = np.maximum.reduceat(np.abs(F).max(1), off[:-1])
        keep = fm <= fmax_filter
        atom_keep = np.repeat(keep, n)
        print(f"fmax filter {fmax_filter} eV/A: keep {keep.sum()}/{len(n)} structures", flush=True)
        Z, R, F, n, E, src = Z[atom_keep], R[atom_keep], F[atom_keep], n[keep], E[keep], src[keep]
        off = np.concatenate([[0], np.cumsum(n)])
    return dict(Z=Z, R=R, F=F, n=n, E=E, off=off, src=src, names=[os.path.basename(d.rstrip("/")) for d in dirs])


def load_packed(d):
    """Memory-mapped packed dataset (data/pack.py): one shared page-cache copy for all ranks."""
    D = {k: np.load(os.path.join(d, f"{k}.npy"), mmap_mode="r") for k in ("Z", "R", "F", "n", "E", "off", "src")}
    D["n"], D["E"], D["off"], D["src"] = (np.asarray(D[k]) for k in ("n", "E", "off", "src"))  # small arrays
    D["is_val"] = np.load(os.path.join(d, "is_val.npy"))
    D["names"] = json.load(open(os.path.join(d, "meta.json")))["names"]
    return D


def formula_split(D, frac_val=0.05, seed=0):
    """Split by chemical formula so validation molecules are unseen compositions."""
    is_val = np.zeros(len(D["n"]), bool)
    for k in range(len(D["n"])):
        z = D["Z"][D["off"][k]:D["off"][k + 1]]
        key = ",".join(map(str, np.bincount(z, minlength=54)))
        h = int(hashlib.md5((key + str(seed)).encode()).hexdigest()[:8], 16) / 16 ** 8
        is_val[k] = h < frac_val
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0]


def fit_e0(D, idx):
    counts = np.zeros((len(idx), len(ELEMENTS)))
    zmap = {z: k for k, z in enumerate(ELEMENTS)}
    for r, k in enumerate(idx):
        for z in D["Z"][D["off"][k]:D["off"][k + 1]]:
            counts[r, zmap[int(z)]] += 1
    e0, *_ = np.linalg.lstsq(counts, D["E"][idx], rcond=None)
    return e0


def make_batch(D, ids):
    Z, R, F, b = [], [], [], []
    for m, k in enumerate(ids):
        s, e = D["off"][k], D["off"][k + 1]
        Z.append(np.asarray(D["Z"][s:e], np.int64)); R.append(np.asarray(D["R"][s:e])); F.append(np.asarray(D["F"][s:e])); b.append(np.full(e - s, m))
    return (torch.from_numpy(np.concatenate(Z)), torch.from_numpy(np.concatenate(R)),
            torch.from_numpy(np.concatenate(F)), torch.from_numpy(np.concatenate(b)),
            torch.from_numpy(D["E"][ids]).float(), torch.from_numpy(D["n"][ids]).float())


def evaluate(model, D, idx, bs=128):
    eE, eF, nF = [], 0.0, 0
    sE, sF = [], 0.0
    for s in range(0, len(idx), bs):
        Z, R, F, b, E, n = make_batch(D, idx[s:s + bs])
        Ep, Fp = batched_energy_forces(model, Z, R, b, len(n), create_graph=False)
        eE.append(((Ep.detach() - E) / n).abs()); sE.append(((Ep.detach() - E) / n) ** 2)
        eF += (Fp - F).abs().sum().item(); sF += ((Fp - F) ** 2).sum().item(); nF += F.numel()
    eE, sE = torch.cat(eE), torch.cat(sE)
    return dict(E_mae_meV_atom=1e3 * eE.mean().item(), E_rmse_meV_atom=1e3 * sE.mean().sqrt().item(),
                F_mae_meV_A=1e3 * eF / nF, F_rmse_meV_A=1e3 * math.sqrt(sF / nF))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=None)
    ap.add_argument("--packed", default=None, help="packed dataset dir from data/pack.py (mmap, shared)"); ap.add_argument("--out", required=True)
    ap.add_argument("--F", type=int, default=64); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--rbf", type=int, default=16); ap.add_argument("--rc", type=float, default=5.0)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=float, default=50); ap.add_argument("--wE", type=float, default=1.0)
    ap.add_argument("--wF", type=float, default=10.0); ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fmax_filter", type=float, default=15.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--f0", type=float, default=0.0, help="force weight scale (eV/A); 0 = plain MSE")
    ap.add_argument("--src_weights", type=float, nargs="*", default=None,
                    help="sampling weight per --data source (same order)")
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    if a.packed:
        D = load_packed(a.packed)
        tr, va = np.nonzero(~D["is_val"])[0], np.nonzero(D["is_val"])[0]
    else:
        D = load(a.data, a.fmax_filter)
        tr, va = formula_split(D)
    rv = np.random.default_rng(0)
    va_sets = {nm: rv.permutation(va[D["src"][va] == si])[:2000] for si, nm in enumerate(D["names"])}
    va_sets = {k: v for k, v in va_sets.items() if len(v)}
    va_eval = np.concatenate(list(va_sets.values()))
    print(f"{len(D['n'])} structures: train {len(tr)}, val {len(va)} (eval on {len(va_eval)})", flush=True)

    model = PaiNN(F=a.F, n_layers=a.layers, n_rbf=a.rbf, rc=a.rc)
    e0 = fit_e0(D, tr)
    if a.init:  # fine-tune: architecture and weights from checkpoint
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        model = PaiNN(**ck0["hparams"]); model.load_state_dict(ck0["state_dict"])
        e0 = model.e0.numpy()
        print(f"initialized from {a.init}", flush=True)
    else:
        model.e0.copy_(torch.tensor(e0, dtype=torch.float32))
        sub = D["F"][: min(len(D["F"]), 5_000_000)]  # subsample: avoid reading the whole mmap
        model.scale.fill_(float(np.sqrt((np.asarray(sub) ** 2).mean())))  # natural force/energy scale
    print("E0 (eV):", dict(zip(ELEMENTS, np.round(e0, 3))), "scale", model.scale.item(), flush=True)

    # data parallel over CPU processes (torchrun): identical init, per-rank batches, grad all-reduce
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        import torch.distributed as dist
        dist.init_process_group("gloo")
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, 0)
    params = [p_ for p_ in model.parameters()]

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    steps = int(a.epochs * len(tr) / (a.bs * world))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.02)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema))
    rng = np.random.default_rng(a.seed + 1000 * rank)
    log = open(os.path.join(a.out, "log.jsonl"), "a") if rank == 0 else None
    # sampling probability per training structure: source weights split evenly within each source
    if a.src_weights:
        sw = np.array(a.src_weights, float); sw /= sw.sum()
        cnt = np.bincount(D["src"][tr], minlength=len(sw))
        prob = sw[D["src"][tr]] / np.maximum(cnt[D["src"][tr]], 1); prob /= prob.sum()
        print("source sampling weights:", dict(zip(D["names"], sw.round(3))), flush=True)
    else:
        prob = None
    best, t0, perm, p = float("inf"), time.time(), rng.permutation(tr), 0
    for step in range(1, steps + 1):
        if prob is not None:
            ids = rng.choice(tr, a.bs, p=prob)
        else:
            if p + a.bs > len(perm):
                perm, p = rng.permutation(tr), 0
            ids = perm[p:p + a.bs]; p += a.bs
        Z, R, F, b, E, n = make_batch(D, ids)
        Ep, Fp = batched_energy_forces(model, Z, R, b, len(n))
        lossE = (((Ep - E) / n) ** 2).mean()
        if a.f0 > 0:  # down-weight atoms with large reference forces: w = 1/(1+|F|/f0)
            w = 1.0 / (1.0 + F.norm(dim=1, keepdim=True) / a.f0)
            lossF = (w * (Fp - F) ** 2).sum() / (w.sum() * 3)
        else:
            lossF = ((Fp - F) ** 2).mean()
        loss = a.wE * lossE + a.wF * lossF
        opt.zero_grad(set_to_none=False)
        for p_ in params:
            if p_.grad is None:
                p_.grad = torch.zeros_like(p_)
        ok = torch.isfinite(loss)
        if ok:
            loss.backward()
        else:
            print(f"rank {rank} step {step}: non-finite loss, contributing zero grad", flush=True)
        if world > 1:
            flat = torch.cat([p_.grad.reshape(-1) for p_ in params] + [ok.float().reshape(1)])
            dist.all_reduce(flat)
            n_ok = flat[-1].item()
            if n_ok == 0:
                continue
            o = 0
            for p_ in params:
                k = p_.numel(); p_.grad.copy_(flat[o:o + k].view_as(p_) / n_ok); o += k
        elif not ok:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step(); sched.step(); ema.update_parameters(model)
        if rank != 0:
            continue
        if step % 200 == 0:
            print(f"step {step}/{steps} loss {loss.item():.4e} (E {lossE.item():.2e} F {lossF.item():.2e}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/step*1e3:.0f} ms/step", flush=True)
        if step % a.eval_every == 0 or step == steps:
            m = {}
            for nm, ids in va_sets.items():
                m.update({f"{nm}/{k}": v for k, v in evaluate(ema.module, D, ids).items()})
            m["F_mae_meV_A"] = float(np.mean([m[f"{nm}/F_mae_meV_A"] for nm in va_sets]))  # model selection: mean over sources
            m.update(step=step, time_h=(time.time() - t0) / 3600)
            print("VAL", json.dumps(m), flush=True); log.write(json.dumps(m) + "\n"); log.flush()
            ck = dict(hparams=ema.module.hparams, state_dict=ema.module.state_dict(), val=m, args=vars(a))
            torch.save(ck, os.path.join(a.out, "last.pt"))
            if m["F_mae_meV_A"] < best:
                best = m["F_mae_meV_A"]; torch.save(ck, os.path.join(a.out, "best.pt"))


if __name__ == "__main__":
    main()
