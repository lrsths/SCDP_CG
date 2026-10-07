"""The enumeration-capable pricing oracle, and the arc primitives it feeds.

Two things live here:

1. `Enumerator` -- a thin marshalling layer over `ppp/julia_src/enumerate.jl`. At a price
   it returns the L best elementary routes in nondecreasing reduced cost PLUS a valid
   lower bound `r_next` on every route it did not return (Assumption 6 of the paper).
   It also exposes `price_exact` (the unmodified labeling, for the certificate) and
   `price_perturbed` (the labeling on shifted ARC costs, which is genuine perturbed
   pricing and therefore the ground truth the single-call sampler is validated against).

2. The primitive representation `z_x`. For a routing pricer the paper takes `z_x` to be
   the arc-incidence vector. We use UNDIRECTED arcs: distances are symmetric, so a route
   and its reverse are the same column, and an undirected primitive makes that identity
   exact instead of approximate.

Node indexing crosses the language boundary exactly as in `cg/pricing.py`:
    Python 0-based: 0 = start depot, 1..n = customers, n+1 = end depot
    Julia  1-based: 1 = origin,      2..n+1 = customers, n+2 = destination
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- arcs

def arc_id_table(n: int) -> np.ndarray:
    """(n+1, n+1) int table mapping an undirected pair {u, v} to its primitive index.

    The end-depot copy n+1 must be folded back to 0 before indexing. Diagonal = -1.
    """
    tab = np.full((n + 1, n + 1), -1, dtype=np.int64)
    k = 0
    for u in range(n + 1):
        for v in range(u + 1, n + 1):
            tab[u, v] = tab[v, u] = k
            k += 1
    return tab


def n_arcs(n: int) -> int:
    return (n + 1) * n // 2


def route_arcs(path0: Sequence[int], n: int, tab: np.ndarray) -> List[int]:
    """Primitive (undirected arc) indices of a 0-based padded node sequence."""
    fold = [0 if v == n + 1 else int(v) for v in path0]
    return [int(tab[fold[i], fold[i + 1]]) for i in range(len(fold) - 1)
            if fold[i] != fold[i + 1]]


def arc_incidence(paths0: Sequence[Sequence[int]], n: int,
                  tab: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """(L, d) sparse 0/1 matrix Z whose row x is the primitive representation z_x."""
    tab = arc_id_table(n) if tab is None else tab
    d = n_arcs(n)
    indptr = [0]
    indices: List[int] = []
    for p in paths0:
        a = route_arcs(p, n, tab)
        indices.extend(a)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float64)
    return sp.csr_matrix((data, np.asarray(indices, dtype=np.int64),
                          np.asarray(indptr, dtype=np.int64)),
                         shape=(len(indptr) - 1, d))


def visit_incidence(paths0: Sequence[Sequence[int]], n: int) -> np.ndarray:
    """(L, n) dense customer incidence `a_x` -- the master's coupling coefficients.

    COUNTS visits. Identical to a 0/1 flag for an elementary route, and the only correct
    coefficient for an ng-route, which may visit a customer more than once and whose
    reduced cost the labeling computes with pi_i subtracted once per visit. See
    `ppp/cg/route.py::visit_vector` for the same reasoning on the master side.
    """
    A = np.zeros((len(paths0), n), dtype=np.float64)
    for r, p in enumerate(paths0):
        for v in p:
            if 1 <= v <= n:
                A[r, v - 1] += 1.0
    return A


# --------------------------------------------------------------------------- oracle

class Enumerator:
    """Pricing oracle over one instance, at any price.

    `distance` is the padded (n+2, n+2) matrix built exactly as in `cg/solver.py`
    (the end depot mirrors the start depot); `load` is padded to (n+2,).
    """

    def __init__(self, jl_main, n: int, distance: np.ndarray, load: Sequence[float],
                 capacity: float):
        self.jl = jl_main
        self.n = int(n)
        self.distance = np.asarray(distance, dtype=float)
        self.load = [float(x) for x in load]
        self.capacity = float(capacity)
        self.origin = 1
        self.destination = self.n + 2
        self.arc_tab = arc_id_table(self.n)
        self.d_arcs = n_arcs(self.n)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_instance(cls, jl_main, inst):
        n = int(inst.num_customers)
        D = np.asarray(inst.distance, dtype=float)
        m = n + 2
        padded = np.zeros((m, m))
        padded[:-1, :-1] = D
        padded[:-1, -1] = D[:, 0]
        padded[-1, :-1] = D[0, :]
        return cls(jl_main, n, padded, list(inst.demand) + [0.0], float(inst.capacity))

    @classmethod
    def from_state(cls, jl_main, coords, demand, capacity):
        """Rebuild the pricing problem from a harvested state (coords + demand + Q).

        Uses the same integer-rounded EUC_2D distances as `cg/instance.py`, so the
        reduced costs match a live CG run exactly.
        """
        xy = np.asarray(coords, dtype=float)
        n = xy.shape[0] - 1
        D = np.rint(np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)))
        m = n + 2
        padded = np.zeros((m, m))
        padded[:-1, :-1] = D
        padded[:-1, -1] = D[:, 0]
        padded[-1, :-1] = D[0, :]
        load = [0.0] + [float(x) for x in np.asarray(demand, dtype=float)] + [0.0]
        return cls(jl_main, n, padded, load, float(capacity))

    # -- internals ---------------------------------------------------------

    def _pg(self, pi, distance=None, exact_dominance=True, path_set=None):
        dist = self.distance if distance is None else distance
        ps = path_set or []
        return self.jl.ESPPRC_Instance(
            self.n, self.origin, self.destination, self.capacity,
            np.ascontiguousarray(dist, dtype=float), self.load,
            [float(p) for p in pi],
            0.0,                       # mu: no fleet constraint in this master
            ps,
            exact_dominate=bool(exact_dominance),
        )

    def _perturbed_distance(self, tau: float, eps: np.ndarray) -> np.ndarray:
        """Fold a primitive shock into the ARC COSTS -- Assumption 2, one line.

        `eps` is a (d_arcs,) vector over undirected arcs. The perturbed pricer solves
        `min_x { c_x - y'a_x - tau z_x' eps }`, so the arc cost drops by `tau*eps`.
        """
        e = np.asarray(eps, dtype=float)
        full = np.zeros((self.n + 1, self.n + 1))
        iu = np.triu_indices(self.n + 1, k=1)
        full[iu] = e
        full = full + full.T
        m = self.n + 2
        padded = np.zeros((m, m))
        padded[:-1, :-1] = full
        padded[:-1, -1] = full[:, 0]
        padded[-1, :-1] = full[0, :]
        return self.distance - tau * padded

    # -- public oracle -----------------------------------------------------

    def enumerate(self, pi, L: int = 100, max_expansions: int = 300_000,
                  dedup: int = 2, time_limit: float = 0.0, dominance: int = 0):
        """The paper's enumeration oracle.

        `dedup=2` (default) treats two orderings of the same customer set as ONE column and
        keeps the cheapest; `dedup=1` only drops reversals (use it when the ARC
        representation matters, e.g. for the perturbation's z_x).

        `dominance` picks the rung of the pricer ladder: 0 = off (the certifying oracle,
        Assumption 6); 1 = state dedup (lossless under `dedup=2`, only faster); 2 = real
        ESPPRC Pareto dominance, which keeps the OPTIMUM exact but truncates the top-L and
        voids the bound. `certified` in the returned dict is the honest flag -- read
        `r_next`/`delta_L` as a bound only when it is True.

        Returns a dict with the L best routes at `pi` in nondecreasing reduced cost, the
        bound `r_next` on everything omitted, and the gap `delta_L`. No negative-rc filter
        and no already-in-master filter: the pool must span the local column family, since
        it is used to estimate an expectation over that family.
        """
        tl = float(time_limit) if time_limit and time_limit > 0 else float("inf")
        dom = int(dominance)
        pg = self._pg(pi)
        (paths, costs, delta_L, r_next, n_exp, n_emit,
         completed, n_pruned) = self.jl.enumerate_best(
            pg, L=int(L), max_expansions=int(max_expansions),
            dedup=int(dedup), dominance=dom, time_limit=tl)
        paths0 = [[int(v) - 1 for v in p] for p in paths]
        # Pareto dominance prunes routes whose dominator may already have been emitted, so
        # the heap top no longer bounds what was dropped. Report `r_next = inf` there --
        # every downstream user of `r_next`/`delta_L` treats them as a BOUND (the depth
        # test, the perturbation budget), and handing them a number that is not one would
        # let R2 silently claim Assumption 6. The raw heap top stays available as
        # `r_next_heap` for diagnostics.
        certified = bool(completed) and dom < 2
        return {
            "paths": paths0,
            "rc": np.asarray([float(c) for c in costs], dtype=float),
            "delta_L": float(delta_L) if certified else float("inf"),
            "r_next": float(r_next) if certified else float("inf"),
            "r_next_heap": float(r_next),
            "n_expanded": int(n_exp),
            "n_emitted": int(n_emit),
            "n_pruned": int(n_pruned),
            "completed": bool(completed),
            "certified": certified,
        }

    def price_exact(self, pi, max_neg_routes: int = 50, exact_dominance: bool = True,
                    time_limit: float = 0.0, existing_paths0=None):
        """The UNMODIFIED labeling pricer -- the certificate path, and a reference."""
        tl = float(time_limit) if time_limit and time_limit > 0 else float("inf")
        ps = [self.jl.eval("Vector{Int64}")([int(v) + 1 for v in p])
              for p in (existing_paths0 or [])]
        pg = self._pg(pi, exact_dominance=exact_dominance, path_set=ps)
        paths, costs, _cpu, completed = self.jl.solveESPPRC(
            pg, max_neg_routes=int(max_neg_routes), time_limit=tl)
        return ([[int(v) - 1 for v in p] for p in paths],
                np.asarray([float(c) for c in costs], dtype=float), bool(completed))

    def price_perturbed(self, pi, tau: float, eps: np.ndarray, time_limit: float = 0.0):
        """GENUINE perturbed pricing: one call to the same oracle on shifted arc costs.

        This is the object the single-call sampler claims to reproduce by rescoring, so
        it is what Stage 0 measures agreement against. Returns the argmin route (or None
        if the family is empty) and its perturbed score.
        """
        tl = float(time_limit) if time_limit and time_limit > 0 else float("inf")
        dist = self._perturbed_distance(tau, eps)
        pg = self._pg(pi, distance=dist)
        paths, costs, _dl, _rn, _ne, _nm, completed, _np = self.jl.enumerate_best(
            pg, L=1, max_expansions=300_000, dedup=1, time_limit=tl)
        if len(paths) == 0:
            return None, float("inf"), bool(completed)
        return ([int(v) - 1 for v in paths[0]], float(costs[0]), bool(completed))
