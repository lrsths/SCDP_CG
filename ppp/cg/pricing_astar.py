"""The A* enumerator as a drop-in CG pricer -- exact, and self-certifying.

`ppp/julia_src/enumerate.jl` returns the L best elementary routes at a price TOGETHER WITH
a valid lower bound `r_next` on every route it did not return. That makes it a legitimate
exact pricer: if the best reduced cost is >= 0 and the search completed, then NO negative
column exists anywhere in the family, which is the CG optimality certificate.

Interface matches `cg/pricing.py::PricingProblem.solve` so `ColumnGeneration` can use either.
`exact_dominance` is accepted and ignored: escalating dominance is the labeling pricer's
knob, not this one. `completed=False` (the expansion or time budget ran out) means an empty
result must NOT be read as optimality -- the same contract the labeling pricer has under a
time limit.

`dominance` selects the RUNG of the paper's pricer ladder:
    0  R1 -- no dominance. True top-L plus a VALID bound on everything omitted, so an empty
             negative set is a genuine optimality certificate. This is the paper's
             Assumption 6 oracle.
    1       state dedup. Provably lossless under dedup=2 and measurably free: on 318 real
             n=35 CG states it returned the IDENTICAL top-50 on all 282 where both runs
             completed, at 1.22x the speed and with 298/318 completions instead of 282.
    2  R2 -- Pareto dominance, what a real labeling pricer does. The pricing OPTIMUM is
             still exact, so termination is still sound, but the top-L is truncated (95.8%
             of R1's kept at n=35) and `r_next` is no longer a certificate of anything.
"""

from typing import List, Tuple

import numpy as np

from .pricing import PricingProblem
from ..enumerate import Enumerator


class AStarPricing:
    def __init__(self, jl_main, n: int, distance: np.ndarray, load, capacity: float,
                 max_neg_routes: int = 50, time_limit: float = 0.0,
                 max_expansions: int = 300_000, dedup: int = 2, dominance: int = 0):
        self.en = Enumerator(jl_main, n, distance, load, capacity)
        self.n = int(n)
        self.max_neg_routes = int(max_neg_routes)
        self.time_limit = float(time_limit) if time_limit and time_limit > 0 else 0.0
        self.max_expansions = int(max_expansions)
        self.dedup = int(dedup)
        self.dominance = int(dominance)
        self.last = {}

    def solve(self, pi, exact_dominance: bool, existing) -> Tuple[List[List[int]], List[float], bool]:
        r = self.en.enumerate(pi, L=self.max_neg_routes, dedup=self.dedup,
                              max_expansions=self.max_expansions, time_limit=self.time_limit,
                              dominance=self.dominance)
        self.last = {"delta_L": r["delta_L"], "r_next": r["r_next"],
                     "n_expanded": r["n_expanded"], "n_emitted": r["n_emitted"],
                     "n_pruned": r["n_pruned"], "certified": r["certified"]}
        rc = np.asarray(r["rc"], dtype=float)
        neg = np.nonzero(rc < -1e-6)[0]
        # A route already in the master cannot be added again; `_absorb` dedups by node
        # tuple, so filtering here would only save work, not change the result.
        return ([r["paths"][i] for i in neg], [float(rc[i]) for i in neg], bool(r["completed"]))


class HybridPricing:
    """Heuristic warm-start, A* once it can cope, exact certificate from A*.

    A* cannot start a CG run: at iteration 1 the reduced costs are huge and its
    2-cycle-free bound is far too optimistic, so the frontier explodes before any path
    reaches the depot (measured: 0 routes at 2M expansions on XML100 n=100, while the
    labeling returns 40 in 1.0 s). But |rc| shrinks as CG proceeds and A* becomes cheap
    exactly where it matters -- 9 ms at convergence on X-n101.

    Policy is self-tuning rather than threshold-based: TRY A* with a modest budget; if it
    completes, its answer is exact and is used. If it does not, fall back to the labeling
    heuristic for that call only. No |rc| cutoff to guess at.

    Correctness: only an A* call that COMPLETED can certify optimality, because only it
    carries a valid bound on the routes it did not return. `completed` is returned as True
    solely in that case, so the driver never reads a heuristic empty result as a proof.
    """

    def __init__(self, jl_main, n, distance, load, capacity, max_neg_routes=50,
                 time_limit=0.0, max_expansions=300_000, dedup=2, dominance=0):
        self.astar = AStarPricing(jl_main, n, distance, load, capacity,
                                  max_neg_routes=max_neg_routes, time_limit=time_limit,
                                  max_expansions=max_expansions, dedup=dedup,
                                  dominance=dominance)
        self.heur = PricingProblem(jl_main, n, distance, load, capacity,
                                   max_neg_routes=max_neg_routes, time_limit=time_limit)
        self.n_exact = 0
        self.n_heur = 0
        self.last = {}

    def solve(self, pi, exact_dominance: bool, existing):
        routes, rcs, completed = self.astar.solve(pi, exact_dominance, existing)
        if completed:
            self.n_exact += 1
            self.last = dict(self.astar.last, mode="astar")
            return routes, rcs, True
        self.n_heur += 1
        r, c, comp = self.heur.solve(pi, exact_dominance, existing)
        self.last = dict(self.astar.last, mode="heur", heur_completed=bool(comp))
        # NEVER True: a heuristic empty result is not a certificate.
        return r, c, False

    @property
    def exact_frac(self):
        t = self.n_exact + self.n_heur
        return self.n_exact / t if t else 0.0
