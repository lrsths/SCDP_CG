"""Bipartite RMP encoder: rows = master constraints, columns = pooled routes.

The existing `ncp.model.EdgeNodeGNN` runs on the customer kNN GEOMETRY and sees the column
pool only through two aggregate scalars (coverage `(A^T y)_i` and pool size). This encoder
instead conditions on the RMP state itself -- every route in the pool is a node carrying its
own cost, primal value, reduced cost and load, joined to the customers it serves. That is
the representation the paper's Section 8 asks for ("an encoder over coupling rows... per-row
features b_i, y_i, (Ap)_i, residual"), and it is the one thing the geometric encoder
structurally cannot express: which columns are currently active and why.

Output contract is identical to EdgeNodeGNN's: one scalar per customer, so the two are
drop-in alternatives everywhere downstream.
"""

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- features

ROW_DIM, COL_DIM = 9, 8


def build_bipartite(coords, demand, capacity, A_disc, c_disc, pool_y, lam, *, dist=None,
                    col_filter="all", p_tol=1e-9):
    """Tensors for one RMP state. `A_disc` is (P, n) incidence, `pool_y` the primal values.

    `col_filter="active"` keeps only columns with p_j > 0, i.e. the current LP basis. The
    graph then has at most n column nodes instead of |pool|, which is what makes the
    encoder's size independent of how long CG has been running -- the "all" variant grows
    with the pool and will not scale past small n. It costs the model any knowledge of the
    non-basic columns, which is exactly what the ablation is for.
    """
    coords = np.asarray(coords, dtype=float)
    n = coords.shape[0] - 1
    A = np.asarray(A_disc, dtype=float).reshape(-1, n)
    c = np.asarray(c_disc, dtype=float).ravel()
    p = np.asarray(pool_y, dtype=float).ravel()
    lam = np.asarray(lam, dtype=float).ravel()
    dem = np.asarray(demand, dtype=float).ravel()
    Q = float(capacity)
    if dist is None:
        d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
        dist = np.rint(d)
    scale = float(dist[dist > 0].mean()) if (dist > 0).any() else 1.0

    cov = A.T @ p                                   # (Ap)_i, over the WHOLE pool
    if col_filter == "active":
        keep = np.nonzero(p > p_tol)[0]
        if len(keep) == 0:
            keep = np.argsort(-p)[:1]
        A, c, p = A[keep], c[keep], p[keep]
    b = np.ones(n)
    xy = coords[1:]
    lo, hi = xy.min(0), xy.max(0)
    xyn = (xy - lo) / np.maximum(hi - lo, 1e-9)
    row = np.stack([
        b,                                          # b_i
        lam / scale,                                # y_i
        cov,                                        # (Ap)_i
        b - cov,                                    # residual_i  <- the paper's ask
        (np.abs(cov - 1.0) < 1e-6).astype(float),   # tight/basic indicator
        dem / max(Q, 1e-9),
        xyn[:, 0], xyn[:, 1],
        dist[0, 1:] / scale,                        # depot distance
    ], axis=1)

    ncust = A.sum(1)
    load = A @ dem
    rc = c - A @ lam
    col = np.stack([
        c / scale,
        load / max(Q, 1e-9),
        p,
        (p > 1e-9).astype(float),                   # in the basis
        rc / scale,
        (rc < -1e-6).astype(float),                 # currently attractive
        ncust / max(n, 1),
        c / np.maximum(ncust, 1) / scale,           # cost per customer served
    ], axis=1)

    ri, ci = np.nonzero(A.T)                        # edges (row i, col j) where a_ij = 1
    return {
        "col_filter": col_filter,
        "row": torch.as_tensor(row, dtype=torch.float32),
        "col": torch.as_tensor(col, dtype=torch.float32),
        "ri": torch.as_tensor(ri, dtype=torch.long),
        "ci": torch.as_tensor(ci, dtype=torch.long),
        "n": n, "P": A.shape[0], "scale": scale,
    }


# --------------------------------------------------------------------------- model

def _agg(msg, index, size):
    """mean + max over `index`; max is what lets a row react to its single best column."""
    m = torch.zeros(size, msg.shape[1], dtype=msg.dtype, device=msg.device)
    cnt = torch.zeros(size, 1, dtype=msg.dtype, device=msg.device)
    m.index_add_(0, index, msg)
    cnt.index_add_(0, index, torch.ones(len(index), 1, dtype=msg.dtype, device=msg.device))
    mean = m / cnt.clamp(min=1.0)
    mx = torch.full((size, msg.shape[1]), -1e30, dtype=msg.dtype, device=msg.device)
    mx = mx.index_reduce_(0, index, msg, "amax", include_self=True)
    mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class BipartiteGNN(nn.Module):
    """Alternating column<-row and row<-column passes; one scalar per customer out."""

    def __init__(self, row_dim=ROW_DIM, col_dim=COL_DIM, hidden=64, layers=3, **_):
        super().__init__()
        self.row_in = _mlp(row_dim, hidden, hidden)
        self.col_in = _mlp(col_dim, hidden, hidden)
        self.to_col = nn.ModuleList(_mlp(hidden * 3, hidden, hidden) for _ in range(layers))
        self.to_row = nn.ModuleList(_mlp(hidden * 3, hidden, hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, d):
        r = self.row_in(d["row"])
        c = self.col_in(d["col"])
        ri, ci = d["ri"], d["ci"]
        for f_col, f_row in zip(self.to_col, self.to_row):
            c = c + f_col(torch.cat([c, _agg(r[ri], ci, c.shape[0])], dim=1))
            r = r + f_row(torch.cat([r, _agg(c[ci], ri, r.shape[0])], dim=1))
        return self.head(r).squeeze(-1)              # (n,)


def build_bipartite_gnn(cfg):
    return BipartiteGNN(hidden=cfg.get("hidden", 64), layers=cfg.get("layers", 3))
