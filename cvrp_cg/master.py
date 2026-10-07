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
from gurobipy import GRB

from .route import Route


class MasterProblem:
    def __init__(self, n: int, big_m: float = 1e4):
        self.n = n
        self.big_m = big_m

        self.model = gp.Model("cvrp_rmp")
        self.model.Params.OutputFlag = 0
        self.model.Params.Method = 1            # dual simplex: stable duals for CG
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

    def status(self) -> int:
        return self.model.Status

    def objective(self) -> float:
        return float(self.model.ObjVal)

    def get_duals(self) -> List[float]:
        """Visit-constraint duals pi_i (>= 0 for the '>=' covering rows in a min model)."""
        return [c.Pi for c in self.visit_constrs]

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
        for a in self.art_vars:
            a.LB = 0.0
            a.UB = 0.0
        self.model.update()
        self.model.optimize()

        if self.model.Status != GRB.OPTIMAL:
            return self.model.Status, float("nan"), []

        chosen = [r for r, v in zip(self.routes, self.y_vars) if v.X > 0.5]
        return self.model.Status, float(self.model.ObjVal), chosen
