"""The single-call sampling oracle (paper Section 6).

One enumeration at the price being perturbed produces a pool `C_L` and an enumeration gap
`Delta_L`. Every perturbation whose primitive shock is smaller than that gap cannot promote
an omitted column past the incumbent (Lemma 7), so the perturbed minimiser already lies in
the pool and is recovered by RESCORING -- no second pricing call. J draws therefore cost
one pricing call plus O(J*L) arithmetic instead of J pricing calls.

Two regimes, both reported:
  * bounded noise, eps ~ Unif[-1,1]^d  -> replay is EXACT once `Delta_L > tau*B*R_L`   (Thm 8)
  * Gaussian noise, eps ~ N(0, sigma^2 I) -> TV distance <= delta_L, exponentially small
    in the shortfall                                                                    (Thm 9)

`R_L = max_{x not in C_L} ||z_x - z_(1)||_1` is over the OMITTED set, which we do not have.
We bound it the only sound way: for binary arc-incidences
`||z_x - z_(1)||_1 <= |z_x| + |z_(1)|`, and `|z_x|` is at most one more than the longest
capacity-feasible route. That is conservative, exactly as the paper says in Section 11
("the tests therefore over-enumerate"), so `exact_replay=True` is trustworthy while
`False` only means "not certified".
"""

from typing import Optional

import numpy as np
import scipy.sparse as sp
from .enumerate import arc_incidence, visit_incidence


class Pool:
    """An enumerated pool with the primitive representation attached."""

    def __init__(self, n: int, paths, rc, r_next: float, capacity: float, demand,
                 arc_tab=None, n_expanded: int = 0, completed: bool = True):
        self.n = int(n)
        self.paths = list(paths)
        self.rc = np.asarray(rc, dtype=float)
        self.r_next = float(r_next)
        self.completed = bool(completed)
        self.n_expanded = int(n_expanded)
        self.Z = arc_incidence(self.paths, self.n, arc_tab)          # (L, d) sparse 0/1
        self.A = visit_incidence(self.paths, self.n)                 # (L, n) dense 0/1
        self.arcs_per_route = np.asarray(self.Z.sum(axis=1)).ravel()
        # longest capacity-feasible route -> worst-case |z_x| over the WHOLE family
        d = np.sort(np.asarray(demand, dtype=float))
        k, tot = 0, 0.0
        for v in d:
            if tot + v > float(capacity):
                break
            tot += v
            k += 1
        self.max_arcs = k + 1

    @classmethod
    def from_bank(cls, n, A, c, y, capacity, demand):
        """A pool given as (incidence, cost) with NO route sequences -- a harvested bank.

        The point of a FIXED bank is that the column set does not depend on y, so
        `min_{x in bank} rc_y(x)` really is a concave piecewise-linear function of y and
        Danskin gives an EXACT gradient for it. With a price-dependent heuristic pool that
        is false: X_H(y) moves with y, the min is not concave, and the whole proximal
        construction is undefined -- not merely biased.

        Sequences are unavailable here, so there is no arc representation z_x and the
        primitive perturbation is unavailable; use tau = 0 (the gradient is then the exact
        Danskin subgradient of D_0 restricted to the bank).
        """
        A = np.asarray(A, dtype=float)
        c = np.asarray(c, dtype=float)
        rc = c - A @ np.asarray(y, dtype=float)
        order = np.argsort(rc)
        obj = cls.__new__(cls)
        obj.n = int(n)
        obj.paths = []
        obj.rc = rc[order]
        obj.r_next = float("inf")
        obj.completed = True
        obj.n_expanded = 0
        obj.Z = sp.csr_matrix((len(order), 0))
        obj.A = A[order]
        obj.arcs_per_route = np.zeros(len(order))
        obj.max_arcs = 1
        return obj

    def __len__(self):
        return len(self.paths) if self.paths else self.A.shape[0]

    @property
    def delta_L(self) -> float:
        """Enumeration gap: how much perturbation budget the pool can absorb."""
        return 0.0 if len(self) == 0 else self.r_next - self.rc[0]

    def R_L(self) -> float:
        """Conservative bound on max_{x omitted} ||z_x - z_(1)||_1 (dual to ||.||_inf)."""
        if len(self) == 0:
            return float(self.max_arcs)
        return float(self.max_arcs + self.arcs_per_route[0])

    def exact_replay(self, tau: float, B: float = 1.0) -> float:
        """Theorem 8: under ||eps||_inf <= B the restricted sampler IS the exact pricer.

        Returns NaN, not True, when the backend supplies no bound (`r_next = inf`, so
        `delta_L = inf` and the test passes vacuously). Only the A* enumerator returns a
        valid `r_next`; the labeling backends and RouteOpt return routes, not a bound on
        the routes they withheld. Reporting 1.00 there would claim a certificate that was
        never computed -- and this log line HAS been misread that way before.
        """
        if len(self) == 0:
            return 0.0
        if not np.isfinite(self.r_next):
            return float("nan")
        return float(self.delta_L > tau * B * self.R_L())


class SingleCallSampler:
    """Rescore a pool under J primitive perturbations. No pricing calls."""

    def __init__(self, tau: float, J: int = 64, noise: str = "uniform",
                 sigma: float = 1.0, rng: Optional[np.random.Generator] = None):
        assert noise in ("uniform", "gaussian")
        self.tau = float(tau)
        self.J = int(J)
        self.noise = noise
        self.sigma = float(sigma)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def draw(self, d: int, J: Optional[int] = None) -> np.ndarray:
        """(d, J) primitive shocks. Uniform is the default: it makes replay EXACT."""
        J = self.J if J is None else J
        if self.noise == "uniform":
            return self.rng.uniform(-1.0, 1.0, size=(d, J))
        return self.rng.normal(0.0, self.sigma, size=(d, J))

    def rescore(self, pool: Pool, eps: np.ndarray) -> dict:
        """Resolve every draw inside the pool.

        The empty route competes at score 0 (it has no arcs, so no shock): our master has
        no fleet row, so `D_0` is built with `min(0, min_x r_x)` -- see `ppp/dual.py`.
        `idx = -1` marks a draw that selected it.
        """
        if len(pool) == 0:
            J = eps.shape[1]
            return {"idx": np.full(J, -1, dtype=int), "score": np.zeros(J),
                    "a_mean": np.zeros(pool.n), "cols": np.zeros(0, dtype=int),
                    "empty_frac": 1.0}
        S = pool.rc[:, None] - self.tau * (pool.Z @ eps)      # (L, J)
        idx = np.argmin(S, axis=0)
        score = S[idx, np.arange(S.shape[1])]
        empty = score > 0.0                                   # the empty route wins
        idx = np.where(empty, -1, idx)
        score = np.where(empty, 0.0, score)
        live = idx[idx >= 0]
        a_mean = pool.A[live].sum(axis=0) / len(idx) if len(live) else np.zeros(pool.n)
        return {"idx": idx, "score": score, "a_mean": a_mean,
                "cols": np.unique(live), "empty_frac": float(empty.mean())}

    # -- the depth test, reported rather than assumed ---------------------

    def depth_report(self, pool: Pool, n_mc: int = 512) -> dict:
        """Everything Theorems 8/9 need, measured on this pool."""
        R_L, dl = pool.R_L(), pool.delta_L
        out = {"L": len(pool), "delta_L": dl, "R_L": R_L, "tau": self.tau,
               "exact_replay": pool.exact_replay(self.tau)}
        if len(pool) == 0:
            out["delta_over_tau"] = 0.0
            out["W_L"] = float("nan")
            out["delta_bound"] = 1.0
            return out
        # W'_L = E max_{x omitted} (z_x - z_(1))'eps, estimated on the pool tail as a
        # stand-in for the omitted set (they are the structurally most distant columns).
        tail = pool.Z[1:] if len(pool) > 1 else pool.Z
        Dz = tail.toarray() - pool.Z[0].toarray()
        e = self.draw(pool.Z.shape[1], n_mc)
        W_L = float(np.mean(np.max(Dz @ e, axis=0)))
        out["W_L"] = W_L
        out["delta_over_tau"] = dl / self.tau if self.tau > 0 else float("inf")
        shortfall = dl / self.tau - W_L if self.tau > 0 else float("inf")
        s = self.sigma if self.noise == "gaussian" else 1.0
        out["delta_bound"] = (float(np.exp(-(shortfall ** 2) / (2 * s * s * R_L * R_L)))
                              if shortfall >= 0 else 1.0)
        return out
