"""Column generation driver for CVRP.

Design A (NCP): an optional `dual_strategy` may shift the dual handed to pricing to a
"lookahead" query q_ell = lambda_ell + delta, used ONLY to generate columns more
aggressively. Correctness is unchanged: convergence is declared solely when EXACT
pricing at the TRUE RMP dual lambda_ell returns no negative-reduced-cost column. With
no strategy (the default) this file reproduces the plain CG loop exactly.
"""

import logging
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
from gurobipy import GRB

from .instance import CVRPInstance
from .master import MasterProblem
from .pricing import PricingProblem
from .route import Route


@dataclass
class CGResult:
    status: str                 # "optimal_over_columns" | "heuristic_ub" | "infeasible_ip" | ...
    lp_bound: float             # converged RMP LP objective
    lp_certified: bool          # True only if exact pricing proved no improving column
    ip_objective: Optional[float]
    routes: List[List[int]]     # selected routes (0-based node sequences)
    num_routes: int
    iterations: int


class ColumnGeneration:
    def __init__(self, instance: CVRPInstance, jl_main,
                 big_m: float = 1e4, max_neg_routes: int = 50,
                 max_iter: int = 10000, pricing_time_limit: float = 0.0,
                 logger: Optional[logging.Logger] = None,
                 dual_strategy: Optional[Callable] = None,
                 batch_selector: Optional[Callable] = None,
                 recorder=None,
                 reduced_cost_tol: float = 1e-6,
                 rearm_dominance: bool = False,
                 filter_backstop: bool = False,
                 fallback_to_standard: bool = False):
        self.inst = instance
        self.n = instance.num_customers
        self.logger = logger or logging.getLogger(__name__)
        self.max_iter = max_iter

        # NCP hooks (all default to the plain-CG code path).
        self.dual_strategy = dual_strategy
        self.batch_selector = batch_selector
        # When True, the true-lambda backstop columns are also passed through the batch
        # selector (default False keeps the backstop UNFILTERED -> bit-for-bit Stage-0/4/5).
        # Correctness is preserved either way: termination still fires only when exact
        # pricing at lambda returns ZERO columns; filtering only shrinks a non-empty
        # improving set, so progress and the LP certificate are unchanged.
        self.filter_backstop = filter_backstop
        # When True, the corrected dual is used ONLY as a cheap heuristic-pricing guide in
        # the EARLY phase: each iteration prices at q under heuristic dominance, and the
        # FIRST time q-heuristic finds no column the solver latches permanently onto the
        # plain standard-CG path (heuristic->exact pricing at the TRUE dual lambda). This
        # replaces the expensive "exact-at-q + exact backstop" tail (CASE B) with standard
        # CG's cheap heuristic draining, paying exact only to certify convergence.
        # Correctness is unchanged (termination is still exact pricing at lambda = empty).
        self.fallback_to_standard = fallback_to_standard
        self.recorder = recorder
        self.reduced_cost_tol = reduced_cost_tol
        self.rearm_dominance = rearm_dominance
        self.espprc_calls = 0

        # Pad the (n+1)x(n+1) distance matrix with a split end depot at index n+1.
        # The end depot mirrors the start depot: dist[i, end] = dist[i, 0] etc.
        D = instance.distance
        m = self.n + 2
        padded = np.zeros((m, m))
        padded[:-1, :-1] = D
        padded[:-1, -1] = D[:, 0]
        padded[-1, :-1] = D[0, :]
        padded[-1, -1] = 0.0
        self.distance = padded
        self.load = list(instance.demand) + [0.0]   # depot end demand = 0

        self.master = MasterProblem(self.n, big_m=big_m)
        self.pricing = PricingProblem(
            jl_main, self.n, self.distance, self.load,
            instance.capacity, max_neg_routes=max_neg_routes,
            time_limit=pricing_time_limit,
        )

    def _route_cost(self, nodes: List[int]) -> float:
        return float(sum(self.distance[nodes[i], nodes[i + 1]]
                         for i in range(len(nodes) - 1)))

    def _initial_routes(self) -> List[Route]:
        """One single-customer route 0 -> i -> end per capacity-feasible customer."""
        routes = []
        end = self.n + 1
        for i in range(1, self.n + 1):
            if self.load[i] > self.inst.capacity:
                self.logger.warning(
                    "Customer %d demand %.1f exceeds capacity %.1f; instance is infeasible.",
                    i, self.load[i], self.inst.capacity)
                continue
            nodes = [0, i, end]
            routes.append(Route(nodes=nodes, cost=self._route_cost(nodes)))
        return routes

    # ---- NCP plumbing -------------------------------------------------------

    def _price(self, pi, exact_dom):
        """Counted entry point to the Julia ESPPRC pricer."""
        self.espprc_calls += 1
        return self.pricing.solve(list(pi), exact_dom, self.master.routes)

    def _absorb(self, routes) -> List[Route]:
        """Add priced node-sequences as columns; return only the genuinely-new ones."""
        added = []
        for nodes in routes:
            r = Route(nodes=nodes, cost=self._route_cost(nodes))
            if self.master.add_column(r):
                added.append(r)
        return added

    def _visit(self, nodes) -> np.ndarray:
        """0/1 incidence over customers 1..n for a 0-based node sequence."""
        v = np.zeros(self.n)
        for x in nodes:
            if 1 <= x <= self.n:
                v[x - 1] = 1.0
        return v

    def _select(self, routes, red_costs, q, state):
        """Stage-5 batch filter: keep only the selector's chosen candidate columns.

        Default (no selector) returns the priced routes unchanged -> bit-for-bit Stage-0/4.
        Applied to GUIDE-priced candidates only; the true-lambda backstop is never filtered
        (it is the certificate path and must add whatever it finds to guarantee progress).
        """
        if self.batch_selector is None or not routes or state is None:
            return routes, red_costs
        inc = np.array([self._visit(r) for r in routes], dtype=float)
        rc = np.asarray(red_costs, dtype=float) if red_costs else np.zeros(len(routes))
        idx = list(self.batch_selector(inc, rc, q, state))
        sel_routes = [routes[i] for i in idx]
        sel_rc = [float(red_costs[i]) for i in idx] if red_costs else red_costs
        return sel_routes, sel_rc

    def _build_state(self, iteration: int, lam: np.ndarray, phase_one_done: bool):
        from ncp.recorder import CGState   # lazy: only when a strategy/recorder is active
        routes = self.master.routes
        if routes:
            pool_inc = np.array([r.visit_vector(self.n) for r in routes], dtype=np.int8)
            pool_cost = np.array([r.cost for r in routes], dtype=float)
            pool_y = np.asarray(self.master.get_primal(), dtype=float)
        else:
            pool_inc = np.zeros((0, self.n), dtype=np.int8)
            pool_cost = np.zeros(0)
            pool_y = np.zeros(0)
        return CGState(
            iteration=iteration, n=self.n, capacity=float(self.inst.capacity),
            lam=np.asarray(lam, dtype=float), rmp_obj=self.master.objective(),
            phase_one_done=phase_one_done, pool_incidence=pool_inc,
            pool_cost=pool_cost, pool_y=pool_y,
            demand=np.asarray(self.inst.demand[1:self.n + 1], dtype=float),
            coords=np.asarray(self.inst.coords, dtype=float),
            fleet_hint=int(getattr(self.inst, "fleet_hint", 0)),
        )

    def _record(self, state, q, added, red_costs, decisive_exact, backstop_used,
                calls_before, walls):
        if self.recorder is None:
            return
        if added:
            inc = np.array([r.visit_vector(self.n) for r in added], dtype=np.int8)
            cost = np.array([r.cost for r in added], dtype=float)
            # Achieved reduced cost (most-negative-first ordering from the pricer); pad
            # defensively in case dedup dropped some priced routes.
            rc = np.asarray(red_costs[:len(added)], dtype=float)
            if len(rc) < len(added):
                rc = np.concatenate([rc, np.full(len(added) - len(rc), np.nan)])
        else:
            inc = np.zeros((0, self.n), dtype=np.int8)
            cost = np.zeros(0)
            rc = np.zeros(0)
        state.q = np.asarray(q, dtype=float)
        state.added_incidence = inc
        state.added_cost = cost
        state.added_reduced_cost = rc
        state.exact_dominance = bool(decisive_exact)
        state.backstop_used = bool(backstop_used)
        state.espprc_calls_this_iter = self.espprc_calls - calls_before
        state.wall = walls
        self.recorder.log_iteration(state)

    # ------------------------------------------------------------------------

    def solve(self) -> CGResult:
        for r in self._initial_routes():
            self.master.add_column(r)

        exact = False              # dominance escalation flag (heuristic -> exact)
        guide_done = False         # fallback_to_standard latch: guide exhausted -> standard
        lp_certified = False
        iteration = 0
        use_hooks = self.dual_strategy is not None or self.recorder is not None

        def _fail(status: str) -> CGResult:
            return CGResult(status, float("nan"), False, None, [], 0, iteration)

        while iteration < self.max_iter:
            iteration += 1
            t0 = time.perf_counter()
            self.master.solve_lp()

            if self.master.status() != GRB.OPTIMAL:
                self.logger.error("Master LP returned status %s; aborting.",
                                  self.master.status())
                return _fail("master_failed")

            if not self.master.phase_one_done and self.master.max_artificial() < 1e-6:
                self.master.complete_phase_one()
                # Pinning the artificials modifies the model, which invalidates the
                # current dual solution, so re-optimize before reading duals.
                self.master.solve_lp()
                if self.master.status() != GRB.OPTIMAL:
                    self.logger.error("Master LP non-optimal after phase-one (status %s).",
                                      self.master.status())
                    return _fail("master_failed")
                self.logger.info("Phase-one complete (artificials at zero).")

            pi = np.asarray(self.master.get_duals(), dtype=float)   # lambda_ell (TRUE dual)
            t_master = time.perf_counter() - t0

            # ---- query the dual strategy (default: identity) ----
            state = self._build_state(iteration, pi, self.master.phase_one_done) \
                if use_hooks else None
            t_s0 = time.perf_counter()
            if self.dual_strategy is None or guide_done:
                # no strategy, or guide already exhausted -> run plain standard CG at lambda.
                q, is_identity = pi, True
            else:
                qres = self.dual_strategy(pi, state)
                if qres is None:
                    q, is_identity = pi, True
                else:
                    q = np.asarray(qres, dtype=float)
                    is_identity = np.allclose(q, pi, rtol=0.0, atol=0.0)
            t_strategy = time.perf_counter() - t_s0

            calls_before = self.espprc_calls
            t_p0 = time.perf_counter()
            tb = [0.0]                     # batch-selection wall accumulated this iter

            def _walls():
                # batch selection runs inside the pricing window; report it separately so
                # "pricing" stays pure ESPPRC time and the batch overhead is visible.
                return {"master": t_master, "strategy": t_strategy,
                        "pricing": time.perf_counter() - t_p0 - tb[0],
                        "batch": tb[0]}

            def _absorb_selected(routes, rcs, dual=q):
                ts = time.perf_counter()
                routes, rcs = self._select(routes, rcs, dual, state)
                tb[0] += time.perf_counter() - ts
                return self._absorb(routes), rcs

            # =================================================================
            #  GUIDE PHASE (fallback_to_standard) — q used as a heuristic-only guide.
            #  On the first stall, latch onto standard CG (fall through to CASE A at
            #  lambda); never run the expensive exact-at-q / exact-backstop tail.
            # =================================================================
            if self.fallback_to_standard and not is_identity:
                routes_q, rc_q, _comp_q = self._price(q, False)        # heuristic at q only
                added, rc_q = _absorb_selected(routes_q, rc_q, q)
                if added:
                    self.logger.info(
                        "iter %3d | GUIDE(heur) RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                        iteration, self.master.objective(), len(added), min(rc_q))
                    self._record(state, q, added, rc_q, False, False, calls_before, _walls())
                    continue
                # guide exhausted under heuristic -> switch to standard CG for good.
                guide_done = True
                is_identity = True   # fall through to CASE A (heuristic->exact at lambda)

            # =================================================================
            #  CASE A — identity (q == lambda): the plain two-phase CG loop.
            # =================================================================
            if is_identity:
                routes, red_costs, completed = self._price(pi, exact)
                added, red_costs = _absorb_selected(routes, red_costs)
                self.logger.info(
                    "iter %3d | exact_dom=%-5s | RMP_obj=%12.3f | priced %d columns%s%s",
                    iteration, exact, self.master.objective(), len(added),
                    f" (min rc {min(red_costs):.4f})" if red_costs else "",
                    "" if completed else " [pricing TIMED OUT]")
                self._record(state, pi, added, red_costs, exact, False,
                             calls_before, _walls())
                if added:
                    continue                       # progress; keep `exact` as-is (baseline)
                if not exact:
                    exact = True                   # confirm with exact dominance
                    continue
                lp_certified = completed
                break

            # =================================================================
            #  CASE B — corrected (q != lambda): guide + exact-@-lambda backstop.
            # =================================================================
            # 1) price at the GUIDE dual q, at the current dominance level.
            routes_q, rc_q, comp_q = self._price(q, exact)
            added, rc_q = _absorb_selected(routes_q, rc_q)
            if added:
                self.logger.info(
                    "iter %3d | GUIDE exact_dom=%-5s | RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                    iteration, exact, self.master.objective(), len(added), min(rc_q))
                self._record(state, q, added, rc_q, exact, False, calls_before, _walls())
                continue

            # 2) guide stalled on heuristic dominance -> escalate the guide first (cheap).
            if not exact:
                exact = True
                routes_qx, rc_qx, comp_qx = self._price(q, True)
                added, rc_qx = _absorb_selected(routes_qx, rc_qx)
                if added:
                    self.logger.info(
                        "iter %3d | GUIDE exact_dom=True  | RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                        iteration, self.master.objective(), len(added), min(rc_qx))
                    self._record(state, q, added, rc_qx, True, False, calls_before, _walls())
                    continue

            # 3) BACKSTOP: exact-dominance pricing at the TRUE dual lambda (the certificate).
            #    Optionally filter to the same batch budget (rc_b is at lambda, so the
            #    selector ranks/filters these certificate columns at the true dual).
            routes_b, rc_b, comp_b = self._price(pi, True)
            if self.filter_backstop:
                added, rc_b = _absorb_selected(routes_b, rc_b, pi)
            else:
                added = self._absorb(routes_b)
            if added:
                self.logger.info(
                    "iter %3d | BACKSTOP @lambda    | RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                    iteration, self.master.objective(), len(added), min(rc_b))
                self._record(state, q, added, rc_b, True, True, calls_before, _walls())
                if self.rearm_dominance:
                    exact = False                  # optional: re-arm fast guide pricing
                continue

            # 4) guide AND true-dual backstop both empty -> converged iff completed.
            self.logger.info(
                "iter %3d | BACKSTOP @lambda    | RMP_obj=%12.3f | no column%s",
                iteration, self.master.objective(),
                "" if comp_b else " [pricing TIMED OUT]")
            self._record(state, q, [], rc_b, True, True, calls_before, _walls())
            lp_certified = comp_b
            break
        else:
            self.logger.warning("Hit max_iter=%d without convergence.", self.max_iter)
            return CGResult("max_iter", self.master.objective(), False, None, [], 0, iteration)

        lp_bound = self.master.objective()
        if not self.master.phase_one_done:
            self.logger.warning("CG stopped but artificials are still positive: "
                                "instance is infeasible (cannot cover all customers).")
            result = CGResult("infeasible_lp", lp_bound, lp_certified, None, [], 0, iteration)
            if self.recorder is not None:
                self.recorder.finalize(result)
            return result

        status, ip_obj, chosen = self.master.solve_integer()
        if status != GRB.OPTIMAL:
            self.logger.error("Integer master infeasible/failed over the generated "
                              "columns (status %s).", status)
            result = CGResult("infeasible_ip", lp_bound, lp_certified, None, [], 0, iteration)
            if self.recorder is not None:
                self.recorder.finalize(result)
            return result

        routes_out = [r.nodes for r in chosen]
        result = CGResult(
            status="optimal_over_columns" if lp_certified else "heuristic_ub",
            lp_bound=lp_bound,
            lp_certified=lp_certified,
            ip_objective=ip_obj,
            routes=routes_out,
            num_routes=len(routes_out),
            iterations=iteration,
        )
        if self.recorder is not None:
            self.recorder.finalize(result)
        return result
