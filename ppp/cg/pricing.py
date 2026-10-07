"""Pricing problem: call the Julia ESPPRC labeling solver to generate columns."""

from typing import List, Tuple

import numpy as np

from .route import Route


class PricingProblem:
    """Thin Python wrapper over the Julia ESPPRC engine.

    Node indexing crosses the language boundary here:
        Python 0-based: 0 = start depot, 1..n = customers, n+1 = end depot
        Julia  1-based: 1 = origin,      2..n+1 = customers, n+2 = destination
    """

    def __init__(self, jl_main, n: int, distance: np.ndarray, load: List[float],
                 capacity: float, max_neg_routes: int = 50, time_limit: float = 0.0):
        self.jl = jl_main
        self.n = n
        self.distance = distance          # padded (n+2, n+2)
        self.load = [float(x) for x in load]   # padded (n+2,)
        self.capacity = float(capacity)
        self.max_neg_routes = max_neg_routes
        # Per-call wall-clock cap on the labeling search (0 / <=0 means no limit).
        self.time_limit = float(time_limit) if time_limit and time_limit > 0 else float("inf")
        self.origin = 1
        self.destination = n + 2

    def solve(self, pi: List[float], exact_dominance: bool,
              existing: List[Route]) -> Tuple[List[List[int]], List[float], bool]:
        """Return (routes_0based, reduced_costs, completed).

        `completed` is False when the labeling hit its time limit, in which case a
        result of "no routes" must not be read as a proof of LP optimality.
        """
        # Existing routes (1-based) so the labeling skips already-known paths.
        path_set = [
            self.jl.eval("Vector{Int64}")([v + 1 for v in r.nodes]) for r in existing
        ]

        pg = self.jl.ESPPRC_Instance(
            self.n,
            self.origin,
            self.destination,
            self.capacity,
            self.distance,
            self.load,
            [float(p) for p in pi],
            0.0,                 # mu: no fleet constraint in the minimal master
            path_set,
            exact_dominate=exact_dominance,
        )

        set_path, set_cost, _cpu, completed = self.jl.solveESPPRC(
            pg, max_neg_routes=self.max_neg_routes, time_limit=self.time_limit)

        routes = [[int(v) - 1 for v in p] for p in set_path]   # back to 0-based
        costs = [float(c) for c in set_cost]
        return routes, costs, bool(completed)
