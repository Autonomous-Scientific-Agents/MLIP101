"""Small PaiNN for organic molecules. Conservative forces (F = -dE/dR).

One core routine (`atom_energies`) works on a flat pair list, so the same weights serve:
  - batched training (many molecules concatenated, pairs never cross molecules)
  - compiled single-molecule inference with a fixed-capacity padded pair list
"""
import math
import torch
import torch.nn as nn

ELEMENTS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]  # H C N O F P S Cl Br I


def cosine_cutoff(d, rc):
    return 0.5 * (torch.cos(math.pi * d / rc) + 1.0) * (d < rc)


class RBF(nn.Module):
    def __init__(self, n, rc):
        super().__init__()
        self.register_buffer("freqs", torch.arange(1, n + 1) * math.pi / rc)

    def forward(self, d):  # d: [P]
        return torch.sin(self.freqs * d[:, None]) / d[:, None]


class Message(nn.Module):
    def __init__(self, F, n_rbf):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(F, F), nn.SiLU(), nn.Linear(F, 3 * F))
        self.W = nn.Linear(n_rbf, 3 * F)
        self.F = F

    def forward(self, s, v, i, j, rbf, fc, unit):
        x = self.phi(s)[j] * (self.W(rbf) * fc[:, None])
        ds, dvv, dvs = x.split(self.F, dim=-1)
        dv = dvv[:, None, :] * v[j] + dvs[:, None, :] * unit[:, :, None]
        s = s + torch.zeros_like(s).index_add_(0, i, ds)
        v = v + torch.zeros_like(v).index_add_(0, i, dv)
        return s, v


class Update(nn.Module):
    def __init__(self, F):
        super().__init__()
        self.U = nn.Linear(F, F, bias=False)
        self.V = nn.Linear(F, F, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * F, F), nn.SiLU(), nn.Linear(F, 3 * F))
        self.F = F

    def forward(self, s, v):
        Uv, Vv = self.U(v), self.V(v)
        vn = torch.sqrt((Vv ** 2).sum(1) + 1e-8)
        a = self.mlp(torch.cat([s, vn], -1))
        avv, asv, ass = a.split(self.F, -1)
        v = v + avv[:, None, :] * Uv
        s = s + asv * (Uv * Vv).sum(1) + ass
        return s, v


class PaiNN(nn.Module):
    def __init__(self, F=64, n_layers=3, n_rbf=16, rc=5.0):
        super().__init__()
        self.hparams = dict(F=F, n_layers=n_layers, n_rbf=n_rbf, rc=rc)
        zmap = torch.full((119,), -1, dtype=torch.long)
        for k, z in enumerate(ELEMENTS):
            zmap[z] = k
        self.register_buffer("zmap", zmap)
        self.embed = nn.Embedding(len(ELEMENTS), F)
        self.rbf = RBF(n_rbf, rc)
        self.msgs = nn.ModuleList([Message(F, n_rbf) for _ in range(n_layers)])
        self.upds = nn.ModuleList([Update(F) for _ in range(n_layers)])
        self.out = nn.Sequential(nn.Linear(F, F // 2), nn.SiLU(), nn.Linear(F // 2, 1))
        # per-element reference energy and output scale (fit from teacher data)
        self.register_buffer("e0", torch.zeros(len(ELEMENTS)))
        self.register_buffer("scale", torch.ones(()))
        self.rc, self.F = rc, F

    def atom_energies(self, zi, pos, i, j, pmask):
        """zi: element indices [N]; pos [N,3]; pair list i<-j [P]; pmask [P] (1 real, 0 pad)."""
        N, F = pos.shape[0], self.F
        rij = pos[j] - pos[i]
        d = torch.sqrt((rij ** 2).sum(-1) + (1.0 - pmask))  # padded pairs: d=1, no nan
        unit = rij / d[:, None]
        rbf = self.rbf(d)
        fc = cosine_cutoff(d, self.rc) * pmask
        s = self.embed(zi)
        v = torch.zeros(N, 3, F, dtype=pos.dtype, device=pos.device)
        for m, u in zip(self.msgs, self.upds):
            s, v = m(s, v, i, j, rbf, fc, unit)
            s, v = u(s, v)
        return self.out(s).squeeze(-1) * self.scale + self.e0[zi]

    def energy_pairs(self, zi, pos, i, j, pmask):
        return self.atom_energies(zi, pos, i, j, pmask).sum()


# ---------------------------------------------------------------- pair lists
def radius_pairs(pos, batch, rc):
    """All ordered pairs within rc, never across molecules. pos [N,3], batch [N] (sorted)."""
    # block-diagonal dense distance per molecule; fine for <=60-atom molecules
    counts = torch.bincount(batch)
    starts = torch.cumsum(counts, 0) - counts
    I, J = [], []
    for s, n in zip(starts.tolist(), counts.tolist()):
        p = pos[s:s + n]
        # exact distances: cdist's matmul path (>25 rows) can give d_ii > 0 -> self-pairs -> 0/0
        d = torch.cdist(p, p, compute_mode="donot_use_mm_for_euclid_dist")
        d.fill_diagonal_(float("inf"))
        ii, jj = torch.nonzero(d < rc, as_tuple=True)
        I.append(ii + s); J.append(jj + s)
    return torch.cat(I), torch.cat(J)


def batched_energy_forces(model, Z, pos, batch, n_mol, create_graph=True):
    """Per-molecule energies [B] and forces [N,3] for a concatenated batch."""
    zi = model.zmap[Z]
    with torch.no_grad():
        i, j = radius_pairs(pos, batch, model.rc)
    pos = pos.requires_grad_(True)
    ea = model.atom_energies(zi, pos, i, j, torch.ones(len(i), dtype=pos.dtype))
    E = torch.zeros(n_mol, dtype=pos.dtype).index_add_(0, batch, ea)
    (g,) = torch.autograd.grad(E.sum(), pos, create_graph=create_graph)
    return E, -g
