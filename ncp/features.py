"""Stage 3 graph featurization (shared by the dataset builder and the GNN strategy).

This is the SINGLE source of truth for turning a CG state into GNN inputs, so training
and deployment compute bit-identical features (no train/serve skew). All quantities are
deploy-available at iteration ell (no final-LB / no horizon T dependence).

Graph: node 0 = depot, nodes 1..n = customers. Edges = symmetric k-NN over distance.
Per-customer scalar output g_theta is predicted in units of `scale` (mean arc distance),
so the deployed correction is `g_theta_normalized * scale`.

`featurize(...)` is pure numpy (the dataset builder stays torch-free). `to_pyg_data(...)`
wraps the numpy dict into a torch_geometric `Data` (imported lazily).
"""

from __future__ import annotations

import numpy as np


def euclid_int(coords: np.ndarray) -> np.ndarray:
    """Integer-rounded EUC_2D distances, matching cvrp_cg.instance (cdist + rint)."""
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    return np.rint(d)


def knn_edges(dist: np.ndarray, k: int) -> np.ndarray:
    """Symmetric k-NN edge_index (2, E) over a distance matrix (depot included)."""
    N = dist.shape[0]
    k = min(k, N - 1)
    pairs = set()
    for i in range(N):
        order = np.argsort(dist[i])
        cnt = 0
        for j in order:
            if j == i:
                continue
            a, b = (i, int(j)) if i < j else (int(j), i)
            pairs.add((a, b))
            cnt += 1
            if cnt >= k:
                break
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    e = np.array(sorted(pairs), dtype=np.int64).T            # (2, P)
    return np.concatenate([e, e[::-1]], axis=1)              # add reverse arcs -> (2, 2P)


def featurize(*, n, capacity, coords, demand, lam, pool_incidence, pool_y,
              delta_local, iteration, fleet_hint=0, knn=10, dist=None):
    """Return a numpy feature dict for one CG state.

    Shapes: coords (n+1,2); demand (n,) customers; lam (n,); delta_local (n,);
    pool_incidence (P,n); pool_y (P,). Returns keys: node (N,Fn), edge_index (2,E),
    edge (E,Fe), glob (Fg,), scale (float), n (int).
    """
    coords = np.asarray(coords, dtype=float)
    demand = np.asarray(demand, dtype=float)
    lam = np.asarray(lam, dtype=float)
    delta_local = np.asarray(delta_local, dtype=float)
    N = n + 1
    if dist is None:
        dist = euclid_int(coords)

    scale = float(dist[dist > 0].mean()) if np.any(dist > 0) else 1.0
    scale = max(scale, 1e-6)

    # node-space duals/demands (depot = 0)
    lam_node = np.concatenate([[0.0], lam])                  # (N,)
    dem_node = np.concatenate([[0.0], demand])               # (N,)
    delta_node = np.concatenate([[0.0], delta_local])        # (N,)

    # fractional coverage: sum of y over columns covering customer i
    P = pool_incidence.shape[0] if pool_incidence is not None else 0
    if P:
        cov = (np.asarray(pool_incidence, dtype=float).T @ np.asarray(pool_y, dtype=float))
    else:
        cov = np.zeros(n)
    cov_node = np.concatenate([[0.0], cov])                  # (N,)

    # rc aggregate over arcs (i -> customer j): rc_ij = dist - lam_j
    rc = dist - lam_node[None, :]                            # (N,N), column j subtracts lam_j
    np.fill_diagonal(rc, np.inf)
    rc_to_cust = rc[:, 1:].copy()                            # only arcs into customers
    rc_min = rc_to_cust.min(axis=1)
    finite = np.where(np.isfinite(rc_to_cust), rc_to_cust, np.nan)
    rc_mean = np.nanmean(finite, axis=1)

    # normalized coords (per-instance min-max)
    lo, hi = coords.min(0), coords.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    xy = (coords - lo) / span                                # (N,2)

    depot_flag = np.zeros(N); depot_flag[0] = 1.0

    node = np.column_stack([
        xy[:, 0], xy[:, 1],
        dem_node / max(capacity, 1e-6),
        lam_node / scale,
        cov_node,
        delta_node / scale,
        rc_min / scale,
        rc_mean / scale,
        depot_flag,
    ]).astype(np.float32)                                    # (N, 9)

    # edges
    ei = knn_edges(dist, knn)
    if ei.shape[1]:
        di = dist[ei[0], ei[1]] / scale
        dd = (dem_node[ei[0]] + dem_node[ei[1]]) / max(capacity, 1e-6)
        edge = np.column_stack([di, dd]).astype(np.float32)  # (E, 2)
    else:
        edge = np.zeros((0, 2), dtype=np.float32)

    glob = np.array([
        float(capacity) / max(demand.mean() * n, 1e-6),      # fleet-tightness proxy
        n / 100.0,
        min(iteration / 60.0, 1.0),                          # iteration progress proxy
        P / 200.0,                                           # pool-size proxy
        float(fleet_hint) / 50.0,
    ], dtype=np.float32)

    return {"node": node, "edge_index": ei.astype(np.int64), "edge": edge,
            "glob": glob, "scale": float(scale), "n": int(n)}


def target_residual(lam_ell, lam_future, delta_local, scale):
    """Per-customer supervised target (normalized): (lam_{ell+k} - lam_ell - Delta)/scale."""
    t = (np.asarray(lam_future, dtype=float) - np.asarray(lam_ell, dtype=float)
         - np.asarray(delta_local, dtype=float))
    return (t / max(scale, 1e-6)).astype(np.float32)


# ---- torch / PyG bridge (lazy import) ----

def to_pyg_data(feat: dict, target=None):
    import torch
    from torch_geometric.data import Data
    N = feat["node"].shape[0]
    n = feat["n"]
    # broadcast globals onto every node
    glob = np.broadcast_to(feat["glob"], (N, feat["glob"].shape[0]))
    x = np.concatenate([feat["node"], glob], axis=1)
    data = Data(
        x=torch.from_numpy(np.ascontiguousarray(x)).float(),
        edge_index=torch.from_numpy(feat["edge_index"]).long(),
        edge_attr=torch.from_numpy(feat["edge"]).float(),
    )
    data.scale = torch.tensor([feat["scale"]], dtype=torch.float32)
    data.n = int(n)
    # customer mask (exclude depot, node 0)
    mask = torch.zeros(N, dtype=torch.bool)
    mask[1:n + 1] = True
    data.cust_mask = mask
    if target is not None:
        y = np.zeros(N, dtype=np.float32)
        y[1:n + 1] = np.asarray(target, dtype=np.float32)
        data.y = torch.from_numpy(y).float()
    return data
