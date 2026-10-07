"""Training the proposal-price predictor -- paper eq. (18).

    min_theta  E_{G,t} [ L_{lambda,tau}(y_tilde_theta ; y^t) ]
             = E_{G,t} [ -D_tau(y_tilde_theta) + ||y_tilde_theta - y^t||^2 / (2 lambda) ]

whose population minimiser at each state is the proximal response `T_{lambda,tau}(y^t)`.
The optimization problem supplies its own target: no optimal dual and no column labels
enter anywhere.

The gradient is FIRST-ORDER and unbiased (up to the truncation bias beta_L, which the
depth test bounds):

    grad_y L = K*E[a(X)] - b + (y - ybar)/lambda            <- from ppp/dual.py

so `theta` is updated with `(dy/dtheta)^T grad_y L`, realised by the surrogate below. The
pricing solver contributes only the sampled columns and never a derivative -- there is no
soft pricer in the graph and no zeroth-order estimator.

Everything is made dimensionless by `lambda = lambda_rel * mean|ybar|` (INVARIANT 2:
dual-relative). With `y_tilde = ybar + u*g` and `u = mean|ybar|`,

    L / u  =  const + <K*a_mean - b, g> + ||g||^2 / (2*lambda_rel)

which is exactly `surrogate()` below: its theta-gradient equals the true one, and dividing
by `u` removes a per-state learning-rate rescale we do not want.
"""

import numpy as np
import torch

from .dual import ProximalObjective, fleet_lower_bound
from .sampler import Pool, SingleCallSampler


def state_pool(en, y, *, L, demand, capacity, max_expansions=300_000,
               backend="astar", exact_dominance=False, time_limit=0.0, light=None,
               bank=None, dominance=0, routeopt=None):
    """Build the pool at price `y`.

    backend="astar"  the enumeration oracle: true top-L plus a VALID bound r_next.
                     `dominance` picks the ladder rung -- 0 the certifying oracle
                     (Assumption 6), 2 real Pareto dominance, which keeps the pricing
                     OPTIMUM but truncates the top-L and voids `r_next`.
    backend="routeopt_exact" / "routeopt_light"
                     RouteOpt's own ng labeling through the pricing bridge -- rungs R3/R4,
                     and the only training backend that matches large-scale DEPLOYMENT.
                     ng-route, so this pool lives in a different (larger) column family
                     than the elementary backends; and like `julia` it returns only
                     negative-rc routes and no bound, so r_next = inf.
    backend="replay" a FIXED harvested bank (A_cand/c_cand). The column set does not move
                     with y, so min over it is concave PWL and Danskin is EXACT for that
                     surrogate D_0 -- the one adaptation that survives a heuristic pricer.
                     Requires tau=0 (no sequences => no arc representation).
    backend="light"  RouteOpt's LIGHT, mirrored in Python (`ppp/light.py`). This is the
                     level deployment actually guides, so it is the aligned choice for a
                     RouteOpt target. No dominance, top-L by rc, no bound (r_next = inf).
    backend="julia"  the stock dominance labeling. It returns only NEGATIVE-reduced-cost
                     routes, capped at L, and supplies NO bound on what it omitted, so
                     `r_next = inf` and every depth test degenerates to "not certified".
                     Dominance also means the top-L is not the top-L (42/50 missing at
                     n=35) -- but it IS what scales, so training on it is worth measuring.
    """
    y = np.asarray(y, dtype=float)
    if backend == "replay":
        A, c = bank
        return Pool.from_bank(A.shape[1], A, c, y, capacity, demand)
    if backend == "light":
        paths, rc, _A, _c = light.pool(y, L=L)
        return Pool(light.n, paths, rc, float("inf"), capacity, demand,
                    arc_tab=light.arc_tab, n_expanded=0, completed=True)
    if backend == "julia":
        paths, rc, completed = en.price_exact(y, max_neg_routes=L,
                                              exact_dominance=exact_dominance,
                                              time_limit=time_limit)
        return Pool(en.n, paths, rc, float("inf"), capacity, demand,
                    arc_tab=en.arc_tab, n_expanded=0, completed=completed)
    if backend.startswith("routeopt"):
        paths, rc, completed = routeopt.pool(y, L=L)
        return Pool(routeopt.n, paths, rc, float("inf"), capacity, demand,
                    arc_tab=routeopt.arc_tab, n_expanded=0, completed=completed)
    r = en.enumerate(y, L=L, max_expansions=max_expansions, dominance=dominance)
    return Pool(en.n, r["paths"], r["rc"], r["r_next"], capacity, demand,
                arc_tab=en.arc_tab, n_expanded=r["n_expanded"], completed=r["completed"])


def surrogate(g, coeff, lam_rel):
    """`<coeff, g> + ||g||^2/(2 lambda_rel)`; d/dtheta == the true gradient of L/u.

    The prox term is differentiated EXACTLY (it is a closed form in theta), not sampled --
    only `coeff = K*a_mean - b` carries Monte-Carlo noise.
    """
    c = torch.as_tensor(coeff, dtype=g.dtype, device=g.device)
    return (c * g).sum() + (g * g).sum() / (2.0 * lam_rel)


def objective_gain(pool_y, pool_yt, samp_y, samp_yt, g, lam_rel, K, u, n):
    """`[D_tau(y_tilde) - prox] - D_tau(ybar)`, normalised by `n*u`. Higher is better.

    At the anchor the objective equals `D_tau(ybar)` (zero prox penalty), so a POSITIVE
    gain means the predicted price is a genuinely better proximal point than doing
    nothing. Both terms use the SAME perturbation draws (common random numbers), so the
    difference is far less noisy than either value.
    """
    gs = np.asarray(g, dtype=float)
    d_score = float(np.mean(samp_yt["score"]) - np.mean(samp_y["score"]))
    return (K * d_score / u + float(gs.sum()) - float(gs @ gs) / (2.0 * lam_rel)) / n
