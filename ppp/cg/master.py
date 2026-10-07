"""Restricted master problem (RMP) for CVRP column generation.

Formulation (set COVERING, minimize total distance, fleet size NOT capped):

    min   sum_r cost_r * y_r  +  M * sum_i a_i
    s.t.  sum_{r ∋ i} y_r + a_i >= 1     for every customer i      (visit[i])
          y_r >= 0,  a_i >= 0

Each customer is served at least once. With EUC_2D costs (triangle inequality) an
over-covered customer can be shortcut out of a route without increasing distance, so
the covering optimum equals the partitioning ('== 1') optimum. We use COVERING because
its LP is far LESS DEGENERATE than partitioning, giving MORE STABLE / less non-unique
visit duals (the reason for the switch), and because it makes the deploy master
consistent with the covering soft-RMP used in training (ncp/soft_rmp.py). The singleton
seed routes guarantee a cover always exists, so the restricted LP and IP are always
feasible.

`a_i` are phase-one artificial variables (big-M penalty) that keep the master
feasible before enough real columns exist; they are driven to zero and then pinned at
zero for the final integer solve. The visit duals pi_i are >= 0 (a '>=' covering row in
a minimization has a nonnegative dual), which the pricing handles unchanged: the reduced
cost is still ``cost_r - sum_{i in r} pi_i`` (fleet dual mu = 0).

Why no `sum(y) <= K` fleet constraint: the 'k' in an Uchoa name is the best-known
vehicle count, not a valid upper bound on routes needed. Hard-capping at it can
make the integer cover infeasible (e.g. X-n101-k25 actually needs 26 routes), and
it introduces a fleet dual whose sign was mishandled in the original pricing code.
Dropping it keeps the master always feasible and the pricing reduced cost simply
``cost_r - sum_{i∈r} pi_i`` (fleet dual mu = 0).
"""

from typing import List, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .route import Route


class MasterProblem:
    def __init__(self, n: int, big_m: float = 1e4):
        self.n = n
        self.big_m = big_m

        self.model = gp.Model("cvrp_rmp")
        self.model.Params.OutputFlag = 0
        self.model.Params.Method = 1            # dual simplex: stable duals for CG
        # One thread, for two reasons. Reproducibility: with Threads unset Gurobi sizes the
        # concurrent solve from the cores it happens to see, so a degenerate RMP can return
        # a DIFFERENT optimal dual vertex depending on machine load -- and the naive arm
        # prices at exactly that raw vertex. Throughput: a sharded sweep already runs one CG
        # per core, and at n=100-200 the multi-threaded master was pure oversubscription
        # (measured: 11 workers accumulating 20 min - 2.5 h of CPU in 22 minutes of wall).
        self.model.Params.Threads = 1
        self.model.ModelSense = GRB.MINIMIZE

        self.routes: List[Route] = []
        self.y_vars: List[gp.Var] = []
        self._keys = set()

        # Artificial variable per customer; coefficient 1 in its own visit constraint.
        self.art_vars: List[gp.Var] = [
            self.model.addVar(lb=0.0, obj=big_m, name=f"art_{i}") for i in range(n)
        ]
        self.visit_constrs: List[gp.Constr] = [
            self.model.addConstr(self.art_vars[i] >= 1.0, name=f"visit[{i}]")
            for i in range(n)
        ]
        self.model.update()
        self.phase_one_done = False
        # du Merle box penalty (baseline B2, ppp/baselines/stabilized.py); absent unless enabled
        self.box_center = None
        self.box_u: List[gp.Var] = []
        self.box_v: List[gp.Var] = []

    def add_column(self, route: Route) -> bool:
        """Add a route as a master column; returns False if it is a duplicate."""
        if route.key() in self._keys:
            return False

        incidence = route.visit_vector(self.n)
        col = gp.Column(
            [incidence[i] for i in range(self.n)],
            self.visit_constrs,
        )
        var = self.model.addVar(lb=0.0, obj=route.cost, column=col,
                                name=f"y_{len(self.routes)}")
        self.y_vars.append(var)
        self.routes.append(route)
        self._keys.add(route.key())
        return True

    def solve_lp(self) -> None:
        self.model.optimize()

    def solve_lp_ipm(self, tol: float) -> None:
        """PDCGM (ppp/baselines/stabilized.py PrimalDualLoop): barrier, NO crossover, stopped
        at relative primal-dual gap `tol` -- a well-centred interior point, not a vertex.
        Goes through `solve_lp` so the RMP timer (ppp/timing.py) counts it."""
        P = self.model.Params
        old = (P.Method, P.Crossover, P.BarConvTol)
        P.Method, P.Crossover, P.BarConvTol = 2, 0, float(min(max(tol, 1e-9), 1.0))
        try:
            self.solve_lp()
        finally:
            P.Method, P.Crossover, P.BarConvTol = old

    def status(self) -> int:
        return self.model.Status

    def objective(self) -> float:
        return float(self.model.ObjVal)

    def get_duals(self) -> List[float]:
        """Visit-constraint duals pi_i (>= 0 for the '>=' covering rows in a min model)."""
        return [c.Pi for c in self.visit_constrs]

    # ---- du Merle box penalty (stabilization baseline B2) ----------------------------
    #
    #   min  c'y + center'(u - v)
    #   s.t. A y + u - v >= 1,   0 <= u, v <= eps
    #
    # The dual is max 1'pi - eps*(w- + w+) with pi in [center - w-, center + w+], so every
    # unit pi_i moves outside the zero-width box around `center` costs eps against the unit
    # gain of the RHS. The visit-row duals stay >= 0 and are the stabilized pricing dual;
    # eps = 0 is the plain RMP.

    def enable_box(self, center, eps) -> None:
        """eps: a scalar, or one width per row."""
        self.box_center = np.asarray(center, dtype=float)
        e = np.broadcast_to(np.asarray(eps, dtype=float), (self.n,))
        for i, c in enumerate(self.visit_constrs):
            ci = float(self.box_center[i])
            self.box_u.append(self.model.addVar(lb=0.0, ub=float(e[i]), obj=ci,
                                                column=gp.Column([1.0], [c]), name=f"bu_{i}"))
            self.box_v.append(self.model.addVar(lb=0.0, ub=float(e[i]), obj=-ci,
                                                column=gp.Column([-1.0], [c]), name=f"bv_{i}"))
        self.model.update()

    def set_box_eps(self, eps) -> None:
        e = np.broadcast_to(np.asarray(eps, dtype=float), (len(self.box_u),))
        for u, v, ei in zip(self.box_u, self.box_v, e):
            u.UB = float(ei)
            v.UB = float(ei)
        self.model.update()

    def set_box_center(self, center) -> None:
        self.box_center = np.asarray(center, dtype=float).copy()
        for u, v, c in zip(self.box_u, self.box_v, self.box_center):
            u.Obj = float(c)
            v.Obj = -float(c)
        self.model.update()

    def true_objective(self) -> float:
        """c'y (+ artificials) without the box penalty term."""
        if not self.box_u:
            return self.objective()
        if self.model.Status != GRB.OPTIMAL:
            # a loop capped by max_iter / time_limit can stop right after adding columns
            # or moving the center, which discards the solution Gurobi held
            self.model.optimize()
        u = np.asarray(self.model.getAttr("X", self.box_u))
        v = np.asarray(self.model.getAttr("X", self.box_v))
        return float(self.model.ObjVal - self.box_center @ (u - v))

    def get_primal(self) -> List[float]:
        """LP values of the route variables y_r (used for fractional coverage features)."""
        if not self.y_vars:
            return []
        return list(self.model.getAttr("X", self.y_vars))

    def max_artificial(self) -> float:
        if not self.art_vars:
            return 0.0
        return max(self.model.getAttr("X", self.art_vars))

    def complete_phase_one(self) -> None:
        """Once artificials are ~0, remove their incentive and pin them at 0."""
        if self.phase_one_done:
            return
        for a in self.art_vars:
            a.Obj = 0.0
            a.UB = 0.0
        self.model.update()
        self.phase_one_done = True

    def solve_integer(self) -> Tuple[int, float, List[Route]]:
        """Solve the binary master over the generated columns (artificials forced 0)."""
        for v in self.y_vars:
            v.VType = GRB.BINARY
        for a in self.art_vars + self.box_u + self.box_v:
            a.LB = 0.0
            a.UB = 0.0
        self.model.update()
        self.model.optimize()

        if self.model.Status != GRB.OPTIMAL:
            return self.model.Status, float("nan"), []

        chosen = [r for r, v in zip(self.routes, self.y_vars) if v.X > 0.5]
        return self.model.Status, float(self.model.ObjVal), chosen
