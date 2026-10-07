"""The smoothed dual `D_tau`, its gradient, and the proximal objective.

This is where the paper's target is defined, and where the one modelling decision this
codebase forces gets made.

**Why there is a `K`.** The paper's full dual is
`D_0(y) = b'y + sum_k min_{x in X_k} r_{k,y}(x)`, one term per Dantzig-Wolfe block, the
blocks coming from a convexity constraint `p_k in simplex`. Our master deliberately has
NO fleet row (`cg/master.py:24-29`: "the 'k' in an Uchoa name is the best-known vehicle
count, not a valid upper bound"), so the fleet dual `mu` is identically 0 and there is no
block structure to sum over -- `D_0` would degenerate into an indicator function.

We restore it the textbook way, with `K` identical blocks each free to stay empty:

    D_tau(y) = 1'y + K * E_eps[ min( 0, min_{x in X} ( c_x - y'a_x - tau z_x'eps ) ) ]
    grad D_tau(y) = 1 - K * E_eps[ a(X_tau(y,eps)) ]                (a(empty) = 0)

i.e. the classical CVRP Lagrangian bound. `K = ceil(sum(demand)/capacity)` by default.

Crucially this touches NEITHER the master NOR the optimality certificate: `D_tau` is used
only to choose WHERE to query. Theorem 13 gives finite exact termination for any proposal
price whatsoever, so a poor `K` costs proposal quality and nothing else.

**Why the gradient is the interesting part.** `1 - K*E[a(X)]` is the expected coverage
residual: positive where the sampled routes over-serve customer i, negative where they
under-serve it. Descent lowers the price of over-served customers. It is m-dimensional,
FIRST-order and unbiased -- no surrogate pricer in the graph (line A) and no
zeroth-order estimator fighting a dimension wall (`perturb_es`).
"""

import numpy as np


def fleet_lower_bound(demand, capacity) -> int:
    """K = ceil(total demand / capacity): the bin-packing bound on vehicles needed."""
    return int(np.ceil(np.asarray(demand, dtype=float).sum() / float(capacity) - 1e-9))


class ProximalObjective:
    """`L_{lambda,tau}(y; ybar) = -D_tau(y) + ||y - ybar||^2 / (2*lambda)`.

    Minimised over `y`, its unique minimiser is the proximal response `T_{lambda,tau}(ybar)`
    of Definition 1 -- the paper's training target. `lambda` sets the look-ahead radius
    around the certifying price; it is the knob that replaces the deploy-time `alpha`, and
    unlike `alpha` it is visible to the objective.
    """

    def __init__(self, K: int, lam: float, n: int, b=None):
        self.K = int(K)
        self.lam = float(lam)
        self.n = int(n)
        self.b = np.ones(n) if b is None else np.asarray(b, dtype=float)

    # -- pieces ------------------------------------------------------------

    def D_tau(self, y, sample) -> float:
        """Monte-Carlo `D_tau(y)` from a rescored sample (`sampler.rescore` output)."""
        return float(self.b @ np.asarray(y, float) + self.K * np.mean(sample["score"]))

    def grad_D(self, sample) -> np.ndarray:
        """`grad D_tau = b - K * E[a(X)]` (Danskin; the empty route contributes 0)."""
        return self.b - self.K * np.asarray(sample["a_mean"], dtype=float)

    # -- the objective and its gradient ------------------------------------

    def value(self, y, ybar, sample) -> float:
        y = np.asarray(y, float); ybar = np.asarray(ybar, float)
        return -self.D_tau(y, sample) + float((y - ybar) @ (y - ybar)) / (2.0 * self.lam)

    def grad(self, y, ybar, sample) -> np.ndarray:
        """`K*E[a(X)] - b + (y - ybar)/lambda`. Unbiased up to the truncation bias beta_L."""
        y = np.asarray(y, float); ybar = np.asarray(ybar, float)
        return -self.grad_D(sample) + (y - ybar) / self.lam

    def residual_certificate(self, g) -> float:
        """`||y - T_{lambda,tau}(ybar)|| <= lambda*||grad L||` -- eq. (13), for diagnostics.

        Stated for the POPULATION gradient: a sampled `||g||` overestimates it by Jensen,
        so this is an indicator, not a certificate, unless paired with a variance estimate.
        """
        return self.lam * float(np.linalg.norm(np.asarray(g, dtype=float)))
