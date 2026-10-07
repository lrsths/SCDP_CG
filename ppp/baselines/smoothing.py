"""Dual smoothing pieces shared by B1 (Pessoa et al. 2018) and B3 (RLSCG(S)).

SHARED VERBATIM with the cutting-stock repo (NCP_CG_CSP/ppp/baselines/smoothing.py); the
problem enters only through `cg.stab_rhs()` and `cg.stab_K(z_rmp)`.

Lagrangian bound of a covering master min c'x s.t. Ax >= b with K identical subproblems:

    L(pi) = b'pi + K * min(0, c*(pi)),      g(pi) = b - K * a_q   (g = b if c* >= 0)

where c* is the minimum reduced cost at pi and a_q the column attaining it. L is a valid
lower bound only if some LP optimum uses at most K columns, so K must be valid:
  CVRP  (no fleet row) K = min(n, z_RMP / (2 min_j d_0j)); ceil(sum d / Q) is NOT valid
        (X-n101-k25 needs 26 routes);
  CSP   K = the first-fit-decreasing roll count (>= the LP roll count).

The stability center (Wentges) is the incumbent: the separation point with the best L.
Only an EXACT, completed pricing call gives the true c*; a heuristic call only bounds it
from above, and an empty heuristic call says nothing. So the incumbent is updated from
exact calls only, and until the first one (CVRP LIGHT phase) the in-point is the previous
iteration's separation point (Neame's rule).
"""
import numpy as np


class DualCenter:
    def __init__(self, init_ref=None, tol: float = 1e-6):
        # init_ref: callable(cg) -> dual, the SPR reference used at the first smoothed
        # iteration only (RLSCG(S)); None for Wentges/Neame from the start.
        self.init_ref = init_ref
        self.tol = tol

    def reset(self, cg):
        self.rhs = np.asarray(cg.stab_rhs(), dtype=float)
        self.K = cg.stab_K
        self.n = len(self.rhs)
        self.pi_hat = None
        self.L_hat = -np.inf
        self.g_hat = None
        self.prev = None           # (pi, g) of the last priced separation point
        self.used_ref = False
        self.n_bound_violations = 0
        self.last_L = None
        self.last_K = None

    def in_point(self, cg):
        """(pi_in, g_in) or (None, None) when there is no reference yet."""
        if self.init_ref is not None and not self.used_ref:
            self.used_ref = True
            return np.asarray(self.init_ref(cg), dtype=float), None
        if self.pi_hat is not None:
            return self.pi_hat, self.g_hat
        if self.prev is not None:
            return self.prev
        return None, None

    def observe(self, pi_sep, rcs, best_inc, exact_valid: bool, z_rmp: float):
        """Record one pricing call at `pi_sep`; returns the subgradient g there.

        rcs: reduced costs the call returned (all < -1e-6); best_inc: visit vector of the
        most negative one (None if empty); exact_valid: the call was exact and completed.
        """
        K = self.K(z_rmp)
        c_star = float(min(rcs)) if len(rcs) else 0.0
        if len(rcs) and best_inc is not None:
            g = self.rhs - K * np.asarray(best_inc, dtype=float)
        else:
            g = self.rhs.copy()
        L = float(self.rhs @ pi_sep + K * min(0.0, c_star))
        self.last_L, self.last_K = L, K
        self.prev = (np.array(pi_sep, dtype=float, copy=True), g)
        if exact_valid and L > self.L_hat:
            self.pi_hat = np.array(pi_sep, dtype=float, copy=True)
            self.L_hat = L
            self.g_hat = g
            if L > z_rmp + self.tol * max(1.0, abs(z_rmp)):
                self.n_bound_violations += 1   # impossible with a valid K and exact c*
        return g


def directional_point(pi_in, pi_out, g_in, alpha: float):
    """Pessoa et al. (2018) directional smoothing at the first call of an iteration.

    pi~ = pi_in + (1-alpha)(pi_out - pi_in) fixes how far to move; the direction is twisted
    toward the in-point subgradient by beta = cos(pi_out - pi_in, pi_g - pi_in), clamped to
    [0, 1]. Degenerate cases (no subgradient, ||g_in|| = 0, pi_out = pi_in) return pi~.
    """
    d_out = pi_out - pi_in
    pi_t = pi_in + (1.0 - alpha) * d_out
    nd = float(np.linalg.norm(d_out))
    if g_in is None or nd <= 0.0:
        return pi_t
    ng = float(np.linalg.norm(g_in))
    if ng <= 0.0:
        return pi_t
    pi_g = pi_in + (g_in / ng) * nd
    d_g = pi_g - pi_in
    beta = float(np.clip(d_out @ d_g / (nd * float(np.linalg.norm(d_g))), 0.0, 1.0))
    rho = beta * pi_g + (1.0 - beta) * pi_out
    d_rho = rho - pi_in
    nr = float(np.linalg.norm(d_rho))
    if nr <= 0.0:
        return pi_t
    step = float(np.linalg.norm(pi_t - pi_in)) / nr
    return np.maximum(0.0, pi_in + step * d_rho)


class PessoaAlpha:
    """Adaptive smoothing coefficient (Pessoa et al. 2018, text and Figure 4).

    After an iteration's mispricing sequence, with g_sep the subgradient of its FIRST call:
    g_sep.(pi_out - pi_in) > 0 means the separation point has not yet passed the maximum of
    L on the segment toward pi_out, so smoothing is too strong: decrease alpha. Otherwise
    increase it. (Table 1 of the paper states the opposite direction; the text is followed.)
    alpha is capped at 0.95, the largest value RLSCG allows: with 1 - alpha shrinking
    geometrically under repeated increases, an uncapped mispricing sequence
    ceil(1/(1-alpha)) calls long becomes unbounded.
    """

    def __init__(self, alpha0: float = 0.5, cap: float = 0.95):
        self.alpha0, self.cap = float(alpha0), float(cap)
        self.alpha = self.alpha0

    def reset(self):
        self.alpha = self.alpha0

    def update(self, g_sep, pi_out, pi_in):
        if g_sep is None or pi_in is None:
            return
        if float(np.dot(g_sep, pi_out - pi_in)) > 0.0:
            self.alpha = max(0.0, self.alpha - 0.1)
        else:
            self.alpha = min(self.cap, self.alpha + 0.1 * (1.0 - self.alpha))
