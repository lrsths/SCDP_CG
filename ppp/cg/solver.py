"""Column generation driver for CVRP -- ppp copy, with Algorithm 1 added.

A copy of ../../cvrp_cg/solver.py. With `proposal=None` it is the original loop
verbatim; the only addition is CASE P below, which implements Algorithm 1 of
`perturb_columns.pdf`:

    one enumeration at the PROPOSAL price  ->  pool + gap
    J primitive perturbations resolved by RESCORING that pool  (no pricing call)
    accept up to M of them on their reduced cost at the TRUE dual
    only if none are accepted, price exactly at the true dual (fallback AND certificate)

so an iteration costs ONE pricing call in the common case and two when the proposals
fail -- the second being the call plain CG already makes. Exactness is untouched:
termination still fires only when exact pricing at lambda returns nothing.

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
    # Column generation and the downstream integer master, timed SEPARATELY. Reporting one
    # number conflates them, and they are not comparable across pricers: the integer master
    # is solved over whatever pool CG produced, and an undominated (LIGHT) pool makes a far
    # harder MIP. Measured on X-n162-k11: CG 214 s / IP 139 s under EXACT, CG 100 s / IP
    # ~6150 s under LIGHT -- so a combined "solve time" says LIGHT is 12.7x slower when its
    # column generation is actually 2x FASTER.
    cg_secs: float = 0.0
    ip_secs: float = 0.0
    # proposal_race is a SIMULATION of pricing at ytilde and at lambda on two servers: the
    # two calls run back to back on one server, so `cg_secs` is the SERIAL wall clock and
    # `cg_secs_par = cg_secs - race_saved` is what the two-server run would take on the same
    # trajectory. Report `cg_secs_par` for race runs; for every other schedule they coincide.
    cg_secs_par: float = 0.0
    race_saved: float = 0.0
    n_race: int = 0
    # schedule "misprice": query calls whose pool held nothing with rc(lambda) < 0, i.e. the
    # calls that triggered a retraction. n_misprice / iterations is the mispricing RATE, and
    # 1 - it is roughly the share of iterations that needed no at-lambda call at all.
    n_misprice: int = 0
    # Heuristic phase of a leveled pricer (routeopt_light): at-lambda iterations completed
    # before the first EXACT-dominance call, and the CG seconds spent by then (net of the
    # race saving). -1 = never escalated. The sticky EXACT tail is everything after it.
    it_light: int = -1
    t_light: float = -1.0


# Named proposal schedules. The ColumnGeneration defaults ARE "race4" -- the measured best
# (2026-09, X hard set, routeopt_exact, ng=16: -27% parallel wall vs keepall4 on 15/15
# instances, -47.5% geomean vs naive on the hard set). They matter only when a `proposal`
# is passed. Research scripts that reproduce archived numbers pin "sequential", the
# pre-2026-09 defaults, explicitly. Pair race4/keepall4 with PerturbedProposal(accept="all").
PROPOSAL_SCHEDULES = {
    "race4": dict(proposal_race=True, proposal_backoff=True, proposal_cooldown=2,
                  proposal_backoff_max=4, proposal_latch=False),
    # race4 with the at-lambda call at the heuristic level until ytilde and heuristic lambda
    # both come up empty (then sticky exact). Identical to race4 under routeopt_exact. Under
    # routeopt_light: same wall as race4 within noise (X hard/fast, two runs), but the lambda
    # call is cancelled in 2% of rounds instead of 70% -- the implementable race on LIGHT.
    "race4L": dict(proposal_race=True, proposal_backoff=True, proposal_cooldown=2,
                   proposal_backoff_max=4, proposal_latch=False,
                   proposal_lambda_level="escalate"),
    # Wentges' mispricing sequence (Pessoa, Sadykov, Uchoa & Vanderbeck, IJOC 2018) instead
    # of the race. One pricing call per iteration at the guide's price; the admission test
    # rc(lambda) < 0 is already computed there for free (ppp/strategy.py), so a mispricing is
    # DETECTED at no cost. When it happens the step is retracted toward the RMP dual WITHOUT
    # re-solving the master -- alpha_k = alpha (1 - k/M) for k = 1..M-1 -- and the sequence
    # always ends at alpha = 0, i.e. pricing at lambda itself, which supplies a column or
    # certifies. One server, and the only at-lambda calls left are the ones that terminate a
    # sequence plus whatever the backoff adds.
    #
    # MEASURED at-lambda calls per iteration (X set, EXACT, QP-free guide, alpha = 1.5): 0.12
    # on X-n110-k13 but 0.90 on X-n125-k30, whose query pool is the worst in the set (the
    # admissible share sits at 0.46-0.64 there). The rate is NOT the barren rate of a race
    # run: a mispricing here also triggers the backoff, which makes the next 2 then 4
    # iterations at-lambda only. "misprice_nb" drops the backoff and "misprice2" adds one
    # retraction step; on X-n125-k30/EXACT they move the rate to 0.80 and 0.21 respectively,
    # at 102 and 133 query calls against 32. Pick per rung, do not assume.
    #
    # Two deliberate deviations from the paper, both measured here:
    #   * every call's columns are absorbed (accept="all"), not only the terminating call's
    #     ([[keep-all-pooled-columns]]: -13.1% -> -53.0% iterations);
    #   * M is fixed rather than derived as ceil(1/(1-alpha)), because our alpha is not
    #     confined to [0,1) -- the QP-free guide's best alpha on the X set is 1.5.
    # The retraction is a Wentges retraction only for an anchor at the RMP dual (cfg
    # anchor=raw), where alpha=0 IS lambda; with a canon anchor alpha=0 is the min-norm dual
    # and only the terminating at-lambda call is conclusive. Correctness does not depend on
    # the anchor, since that call is made either way.
    "misprice": dict(proposal_race=False, proposal_misprice=1, proposal_backoff=True,
                     proposal_cooldown=2, proposal_backoff_max=4, proposal_latch=False),
    "misprice2": dict(proposal_race=False, proposal_misprice=2, proposal_backoff=True,
                      proposal_cooldown=2, proposal_backoff_max=4, proposal_latch=False),
    # no backoff: after a mispricing, query again next iteration. Costs more query calls but
    # the ONLY at-lambda calls left are the ones that terminate a sequence, so this is the
    # lower bound on at-lambda calls per iteration.
    "misprice_nb": dict(proposal_race=False, proposal_misprice=1, proposal_backoff=False,
                        proposal_cooldown=0, proposal_backoff_max=1, proposal_latch=False),
    "keepall4": dict(proposal_race=False, proposal_backoff=True, proposal_cooldown=2,
                     proposal_backoff_max=4, proposal_latch=False),
    "sequential": dict(proposal_race=False, proposal_backoff=False, proposal_cooldown=0,
                       proposal_backoff_max=8, proposal_latch=False),
}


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
                 fallback_to_standard: bool = False,
                 proposal=None,
                 pricer: str = "julia",
                 seed_savings: bool = False,
                 astar_max_expansions: int = 300_000,
                 astar_dominance: int = 0,
                 ng_size: int = 0,
                 solve_ip: bool = True,
                 proposal_latch: bool = False,
                 proposal_cooldown: int = 2,        # defaults = PROPOSAL_SCHEDULES["race4"]
                 proposal_backoff: bool = True,
                 proposal_backoff_max: int = 4,
                 proposal_keep_all: bool = False,
                 proposal_race: bool = True,
                 proposal_misprice: int = 0,   # >0: Wentges sequence, M q-calls per iteration
                 proposal_race_rule: str = "improving",
                 proposal_lambda_level: str = "exact",
                 proposal_pool_follow: bool = False,
                 cg_time_limit: float = 0.0,
                 guide_lambda_test: bool = False,
                 guide_absorb_on_stall: bool = True,
                 guide_latch: bool = False,
                 stabilizer=None):
        self.inst = instance
        self.n = instance.num_customers
        self.logger = logger or logging.getLogger(__name__)
        self.max_iter = max_iter

        # NCP hooks (all default to the plain-CG code path).
        # `proposal` is Algorithm 1 (ppp/strategy.py); None keeps this file bit-identical
        # to cvrp_cg/solver.py.
        self.proposal = proposal
        # `stabilizer` replaces the whole loop with a dual-stabilization baseline
        # (ppp/baselines/stabilized.py: smoothing, du Merle box). It reuses this solver's master,
        # pricer, `_price` and `_absorb_indexed`, so timers and call counts stay comparable.
        self.stabilizer = stabilizer
        self.trace = None           # ppp/itertrace.py, set by enable_trace()
        self._ptag = "lam"          # "q" while pricing away from the RMP dual
        # CASE B has no rc(lambda) test, and `rc(q) < 0` is NOT a termination criterion: at
        # q != lambda thousands of routes keep pricing negative even after the LP is optimal,
        # so the guide path never stalls and the backstop never fires. Traced on n=35: the
        # RMP hit its optimal value at iteration 13 and the loop then ran 100+ more
        # iterations adding 50 columns each, flat. `guide_lambda_test` closes that hole --
        # generate at q, but decide whether the guide is still contributing by rechecking
        # the SAME columns at the true dual. Default False keeps this file's CASE B
        # bit-identical to cvrp_cg/solver.py.
        self.guide_lambda_test = guide_lambda_test
        self.guide_absorb_on_stall = guide_absorb_on_stall   # q-columns are already priced
        self.guide_latch = guide_latch                       # stall once -> guide off for good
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
        # Final integer master over the generated columns. It is a DOWNSTREAM step, not part
        # of column generation, and it dominated the wall clock in the pricer sweeps: on
        # X-n162-k11 it was 139 s of 353 s under EXACT and ~6150 s of 6252 s under LIGHT.
        # Its difficulty depends on the POOL, and LIGHT's undominated pool makes a far harder
        # set-partitioning MIP -- so a wall-clock comparison that includes it measures MIP
        # difficulty, not the pricer. Turn it off for any experiment comparing pricers.
        # CASE P retries the proposal at ytilde EVERY iteration and falls back to lambda
        # whenever nothing new is absorbed. Measured on X-n176-k26: that fallback fired on
        # 79 of the first 80 iterations and on 163 of 285 over a full run, so the guide pays
        # ~1.57 pricing calls per iteration PLUS a pool build, while a naive iteration pays
        # one. With the latch, the FIRST barren proposal turns the guide off for good and
        # the rest of the run is plain CG at lambda -- the same "one strike" rule the
        # LIGHT-guide path already uses (`guide_latch`), which CASE P never got.
        self.proposal_latch = bool(proposal_latch)
        # A one-strike latch fights the measured mechanism. On X-n176-k26 the proposal is
        # barren on 98.6% of first-quarter iterations (mean 0.7 columns admitted) and then
        # becomes the most productive part of the run in Q3 (12.3% barren, 39.7 admitted) --
        # so "turn it off forever the first time it fails" switches it off precisely before
        # it starts working. `cooldown` skips k iterations after a barren proposal instead
        # of killing it, and `backoff` doubles that skip on consecutive failures and resets
        # on success, which drops the early cost without giving up the late payoff.
        self.proposal_cooldown = int(proposal_cooldown)
        self.proposal_backoff = bool(proposal_backoff)
        # Cap the backoff LOW. The productive phase is sticky but its position varies by
        # instance -- X-n176-k26 is barren for ~130 iterations and then productive for ~124,
        # X-n110-k13 is the reverse -- so the schedule cannot know in advance when to look.
        # A cap of 256 let the skip outrun the barren phase entirely (2+4+...+256 = 510
        # iterations) and missed the whole productive stretch, turning backoff into the
        # latch it was meant to avoid. A small cap keeps the probe rate bounded below: the
        # transition is caught within `proposal_backoff_max` iterations however long the
        # barren run is.
        self.proposal_backoff_max = max(int(proposal_backoff_max), 1)
        # Keeping every pooled column is a property of the PROPOSAL
        # (`PerturbedProposal(accept="all")`), not of this driver: the existing control flow
        # already does the right thing with it. Absorb whatever the ytilde pool produced,
        # and reach the at-lambda call only when nothing NEW was added -- which now means
        # the ytilde pool is exhausted (empty, or entirely duplicates) rather than "nothing
        # cleared the rc(lambda) gate". Termination is unchanged: an empty completed pricing
        # at lambda is still what certifies.
        self.proposal_keep_all = bool(proposal_keep_all)   # accepted, no longer used here
        # proposal_race: SIMULATE pricing at ytilde and at lambda in parallel on two pricing
        # servers. Rule: if the ytilde pool holds a column with rc(lambda) < 0, the lambda
        # call is cancelled (its columns are still used if it had already finished);
        # otherwise wait for lambda, which then supplies columns or certifies. There is one
        # server here, so both calls run back to back and each is timed on its own; the
        # iteration is charged what the parallel run would have taken, and the difference
        # accumulates in `race_saved`. The TRAJECTORY is the real one the rule produces.
        # With proposal_backoff, a race whose ytilde pool had nothing improving triggers the
        # cooldown (the lambda-only iterations cost exactly what they do sequentially).
        self.proposal_race = bool(proposal_race)
        self.proposal_misprice = max(int(proposal_misprice), 0)
        # proposal_race_rule: when the lambda call may be cancelled.
        #   "improving"  the ytilde pool holds a column with rc(lambda) < 0 (race4).
        #   "new"        the ytilde pool added ANY new column -- the rule keepall4 already
        #                uses to skip lambda. Under routeopt_light the racing lambda call is
        #                EXACT while the pool is LIGHT, so "improving" makes every round
        #                whose pool is new-but-not-improving wait on an EXACT call that
        #                keepall4 would never have made.
        assert proposal_race_rule in ("improving", "new")
        self.proposal_race_rule = proposal_race_rule
        # proposal_lambda_level: dominance level of CASE P's at-lambda call (the race's
        # lambda call, or the sequential fallback).
        #   "exact"     always the exact level -- the call certifies on its own.
        #   "escalate"  the heuristic level until a round in which neither the ytilde pool
        #               (nothing with rc(lambda) < 0) nor lambda finds a column; then the
        #               shared `exact` flag flips and stays set, exactly as plain CG's CASE A
        #               escalates, and the next at-lambda call certifies. Under routeopt_light
        #               the racing lambda call is otherwise EXACT against a LIGHT pool:
        #               measured 5.6x the ytilde branch (median, X hard), so the 20% of rounds
        #               that must wait for it were 79% of the race time.
        assert proposal_lambda_level in ("exact", "escalate")
        self.proposal_lambda_level = proposal_lambda_level
        # proposal_pool_follow: the ytilde pool's level follows the same escalation. Under
        # routeopt_light the pool is LIGHT; once the shared `exact` flag flips (heuristic
        # pricing at lambda stalled) it is switched to the exact level for the rest of the
        # run, and the backoff is reset so the guide re-engages at once. Measured without
        # it: after escalation the LIGHT pool improved in only 16% of rounds, backoff shut
        # the guide off, and the EXACT tail was 83-91% of the X hard set's wall. A no-op
        # when the pool is already at the exact level (routeopt_exact).
        self.proposal_pool_follow = bool(proposal_pool_follow)
        # cg_time_limit (s, 0 = none): stop CG with status "time_limit" (uncertified) once the
        # REPORTED clock passes it -- serial time minus race_saved, i.e. cg_secs_par, so a
        # simulated race is cut at the same parallel time the tables report. Checked at the
        # top of each iteration, so one iteration (<= ~2 pricing time limits) can overrun.
        self.cg_time_limit = float(cg_time_limit)
        self.race_saved = 0.0
        self.race_log = []          # (iteration, t_ytilde_branch, t_lambda, t_parallel,
                                    #  ytilde_improving, lambda_columns_used,
                                    #  n_new_ytilde_columns, lambda_exact, pool_escalated)
        self.solve_ip = bool(solve_ip)
        self.ip_secs = 0.0
        self.cg_secs = 0.0
        # Incremental pool-matrix cache; see `_pool_matrices`.
        self._inc_buf = None
        self._cost_buf = None
        self._pool_n = 0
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

        self.seed_savings = bool(seed_savings)
        self.master = MasterProblem(self.n, big_m=big_m)
        if pricer in ("astar", "hybrid"):
            # Exact AND self-certifying at astar_dominance=0: the enumerator returns a valid
            # bound on every route it did not return, so "best rc >= 0 and completed" proves
            # optimality. At astar_dominance=2 (ladder rung R2) only the OPTIMUM stays exact
            # -- still enough for termination, not enough to call `r_next` a bound.
            from .pricing_astar import AStarPricing, HybridPricing
            cls = AStarPricing if pricer == "astar" else HybridPricing
            self.pricing = cls(
                jl_main, self.n, self.distance, self.load, instance.capacity,
                max_neg_routes=max_neg_routes, time_limit=pricing_time_limit,
                max_expansions=astar_max_expansions, dominance=astar_dominance)
        elif pricer.startswith("routeopt"):
            # Ladder rungs R3/R4: RouteOpt's own labeling, driven through the pricing bridge
            # so the master here is bit-identical to the one R1/R2 use. RouteOpt is ng-route
            # at EVERY level, so these rungs converge to a DIFFERENT (weaker) LP value than
            # the elementary rungs -- their iteration counts are only comparable to each
            # other, never to R1/R2's.
            from ..routeopt_bridge import RouteOptPricing
            level = pricer.split("_", 1)[1] if "_" in pricer else "exact"
            # ng_size=0 leaves RouteOpt's CVRP default of 8, which never grows
            # (augmentNGRound is VRPTW-only). At n>=100 that default is loose enough to
            # make the perturbed argmin non-elementary almost always; ng_size=16 measured
            # cos 0.400 -> 0.676 for 1.8x pricing cost.
            self.pricing = RouteOptPricing(
                self.n, instance.coords, instance.demand, instance.capacity,
                level=level, max_neg_routes=max_neg_routes,
                time_limit=pricing_time_limit, verify_costs=instance.distance,
                ng_size=(ng_size or None))
        else:
            self.pricing = PricingProblem(
                jl_main, self.n, self.distance, self.load,
                instance.capacity, max_neg_routes=max_neg_routes,
                time_limit=pricing_time_limit,
            )
        if self.proposal is not None:
            # The proposal must GENERATE from the same pricer that later CERTIFIES.
            # Binding the A* enumerator underneath a RouteOpt pricer would put an
            # elementary generator behind an ng certificate, and the two families do not
            # agree on what an improving column is -- the arm would stop measuring a rung.
            if pricer.startswith("routeopt"):
                self.enumerator = self.pricing.as_pool()   # shares the pricer's process
            else:
                from ..enumerate import Enumerator
                self.enumerator = Enumerator(jl_main, self.n, self.distance, self.load,
                                             instance.capacity)
            self.proposal.bind(self.enumerator, instance.demand[1:self.n + 1],
                               instance.capacity)
            inner = getattr(self.proposal, "dual_strategy", None)
            if hasattr(inner, "bind"):
                inner.bind(self.enumerator, instance.demand[1:self.n + 1],
                           instance.capacity)

    def _route_cost(self, nodes: List[int]) -> float:
        return float(sum(self.distance[nodes[i], nodes[i + 1]]
                         for i in range(len(nodes) - 1)))

    def _initial_routes(self) -> List[Route]:
        """Singleton routes (always feasible) plus a Clarke-Wright savings solution.

        Singletons alone leave the RMP dominated by the big-M artificials for the first
        iterations, and the duals there are meaningless -- reduced costs run to -1e4 and any
        bound-guided pricer (the A* enumerator) blows its expansion budget without ever
        reaching the depot. Measured: A*-priced CG died at iteration 2 on XML100 with
        singleton seeding. A savings solution costs milliseconds, makes the master feasible
        with real routes immediately, and the first duals are then in a sane range.
        Correctness is untouched: these are ordinary feasible columns.
        """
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
        if self.seed_savings:
            for nodes in self._savings_routes():
                routes.append(Route(nodes=nodes, cost=self._route_cost(nodes)))
        return routes

    def _savings_routes(self) -> List[List[int]]:
        """Clarke-Wright savings; returns 0-based padded node sequences."""
        n, cap, D = self.n, float(self.inst.capacity), self.distance
        end = n + 1
        load = {i: float(self.load[i]) for i in range(1, n + 1) if self.load[i] <= cap}
        if not load:
            return []
        route = {i: [i] for i in load}          # customer -> its current route (list)
        where = {i: i for i in load}            # customer -> route key
        rload = dict(load)
        sav = []
        cust = sorted(load)
        for a in range(len(cust)):
            for b in range(a + 1, len(cust)):
                i, j = cust[a], cust[b]
                sav.append((D[0, i] + D[0, j] - D[i, j], i, j))
        sav.sort(reverse=True)
        for s, i, j in sav:
            if s <= 0:
                break
            ri, rj = where[i], where[j]
            if ri == rj:
                continue
            if rload[ri] + rload[rj] > cap:
                continue
            Ri, Rj = route[ri], route[rj]
            if Ri[-1] == i and Rj[0] == j:      merged = Ri + Rj
            elif Ri[0] == i and Rj[-1] == j:    merged = Rj + Ri
            elif Ri[-1] == i and Rj[-1] == j:   merged = Ri + Rj[::-1]
            elif Ri[0] == i and Rj[0] == j:     merged = Ri[::-1] + Rj
            else:
                continue                        # both interior: not mergeable
            route[ri] = merged
            rload[ri] += rload[rj]
            for v in Rj:
                where[v] = ri
            del route[rj], rload[rj]
        return [[0] + r + [end] for r in route.values()]

    # ---- NCP plumbing -------------------------------------------------------

    def _price(self, pi, exact_dom):
        """Counted entry point to the Julia ESPPRC pricer. `self._ptag` says whether this
        call is at the RMP dual ("lam") or anywhere else ("q"): timing bucket + trace."""
        self.espprc_calls += 1
        out = self.pricing.solve(list(pi), exact_dom, self.master.routes)
        if self.trace is not None:
            self.trace.priced(out[0], getattr(self, "_ptag", "lam"))
        return out

    def _price_q(self, q, exact_dom):
        """A pricing call at a query price in the main loop (legacy guide paths)."""
        self._ptag = "q"
        try:
            return self._price(q, exact_dom)
        finally:
            self._ptag = "lam"

    def enable_trace(self):
        """Per-iteration trace (ppp/itertrace.py). Timings come from the ppp/timing.py
        accumulator, so attach a CGTimer too (--time-breakdown); without it only the call
        and column counts are real."""
        from ppp.itertrace import IterTrace
        from ppp import timing

        def snap():
            acc = timing._ACC
            t = acc["t"] if acc is not None else {}
            n = acc["n"] if acc is not None else {}
            g = lambda d, k: float(d.get(k, 0.0))
            return {"rmp_s": g(t, "rmp"), "pp_lam_s": g(t, "pp_anchor"),
                    "pp_q_s": g(t, "pp_query"), "n_pp_lam": g(n, "pp_anchor"),
                    "n_pp_q": g(n, "pp_query"),
                    "pp_light_s": g(t, "pp_light"), "pp_exact_s": g(t, "pp_exact"),
                    "n_pp_light": g(n, "pp_light"), "n_pp_exact": g(n, "pp_exact"),
                    "cols_lam": tr.cols["lam"],
                    "cols_q": tr.cols["q"], "qp_s": g(t, "qp"),
                    "gnn_s": max(g(t, "strategy") - g(t, "qp"), 0.0) + g(t, "gnn"),
                    "model_s": g(t, "model"), "race_saved_s": float(self.race_saved)}
        tr = IterTrace(snap)
        self.trace = tr
        return tr

    def _absorb(self, routes) -> List[Route]:
        """Add priced node-sequences as columns; return only the genuinely-new ones."""
        added = []
        for nodes in routes:
            r = Route(nodes=nodes, cost=self._route_cost(nodes))
            if self.master.add_column(r):
                added.append(r)
        if self.trace is not None:
            self.trace.added(routes, len(added))
        return added

    def _absorb_indexed(self, routes) -> List[int]:
        """Like `_absorb`, but return the POSITIONS in `routes` of the genuinely-new columns,
        so per-column data (reduced costs) stays aligned after de-duplication."""
        new = []
        for k, nodes in enumerate(routes):
            if self.master.add_column(Route(nodes=nodes, cost=self._route_cost(nodes))):
                new.append(k)
        if self.trace is not None:
            self.trace.added(routes, len(new))
        return new

    # ---- adapter for the stabilization baselines (ppp/baselines/stabilized.py) ---------------
    # stabilized.py and ppp/baselines/smoothing.py are shared VERBATIM with the cutting-stock
    # repo (NCP_CG_CSP/ppp); these methods are the problem-specific half.

    def stab_has_levels(self) -> bool:
        return True                               # heuristic -> exact escalation exists

    def stab_start(self):
        for r in self._initial_routes():
            self.master.add_column(r)

    def stab_time_limit(self) -> float:
        return self.cg_time_limit

    def stab_rmp(self):
        """Solve the RMP (completing phase one when the artificials vanish); dual or None."""
        m = self.master
        m.solve_lp()
        if m.status() != GRB.OPTIMAL:
            return None
        if not m.phase_one_done and m.max_artificial() < 1e-6:
            m.complete_phase_one()
            m.solve_lp()
            if m.status() != GRB.OPTIMAL:
                return None
        return np.asarray(m.get_duals(), dtype=float)

    def stab_rmp_ipm(self, tol):
        """(dual, primal objective) of the RMP solved by barrier to relative gap `tol`
        (PDCGM), or None. Only called after phase one."""
        m = self.master
        m.solve_lp_ipm(tol)
        if m.status() != GRB.OPTIMAL:
            return None
        return np.maximum(np.asarray(m.get_duals(), dtype=float), 0.0), m.objective()

    def stab_phase_one_done(self) -> bool:
        return self.master.phase_one_done

    def stab_objective(self) -> float:
        return self.master.objective()

    def stab_price(self, pi, exact):
        # stabilized loops price once per iteration: calls before the first exact one are
        # the heuristic phase (same meaning as it_light in the main loop)
        if exact and self.it_light < 0:
            self.it_light = self._n_stab_price
            self.t_light = time.perf_counter() - self._t_solve0
        self._n_stab_price += 1
        routes, rcs, comp = self._price(pi, exact)
        return routes, np.asarray(rcs, dtype=float), bool(comp)

    def stab_call_exact(self, exact) -> bool:
        if exact:
            return True
        lvl = getattr(self.pricing, "level", None)
        return lvl is not None and lvl == getattr(self.pricing, "exact_level", None)

    def stab_absorb(self, cols):
        return self._absorb_indexed(cols)

    def stab_known(self, col) -> bool:
        return tuple(col) in self.master._keys

    def stab_inc(self, cols) -> np.ndarray:
        if not len(cols):
            return np.zeros((0, self.n))
        return np.array([self._visit(c) for c in cols], dtype=float)

    def stab_rhs(self) -> np.ndarray:
        return np.ones(self.n)

    def stab_K(self, z_rmp: float) -> float:
        """Route count K for the Lagrangian bound, valid without a fleet row: every route
        costs >= 2 min_j d_0j and z* <= z_RMP, and an optimal cover can be made exact, so
        sum_r y_r <= min(n, z_RMP / (2 min_j d_0j))."""
        c_min = 2.0 * float(np.min(np.asarray(self.inst.distance)[0, 1:self.n + 1]))
        if c_min <= 0:
            return float(self.n)
        return float(min(self.n, max(z_rmp, 0.0) / c_min))

    def stab_face(self):
        """(A, c, y, rhs) of the current RMP for IPS (ppp/baselines/stabilized.py ips_point):
        pool visit counts, costs, LP values, covering right-hand side."""
        A, c = self._pool_matrices()
        y = np.asarray(self.master.get_primal(), dtype=float)
        return np.asarray(A, dtype=float), np.asarray(c, dtype=float), y, np.ones(self.n)

    def stab_model_time(self, dt: float):
        from ppp import timing
        timing.add("model", dt)

    def stab_tag(self, at: str):
        self._ptag = at

    def stab_iter_begin(self):
        if self.trace is not None:
            self.trace.begin()

    # RLSCG(S) state features (ppp/baselines/rlscg.py)
    def stab_n_cols(self) -> int:
        return len(self.master.routes)

    def stab_col(self, j) -> np.ndarray:
        return np.asarray(self.master.routes[j].visit_vector(self.n), dtype=float)

    def stab_col_waste(self, a) -> float:
        cap = float(self.inst.capacity)
        return (cap - float(np.asarray(a) @ np.asarray(self.inst.demand, dtype=float)[1:self.n + 1])) / cap

    def stab_row_size(self) -> np.ndarray:
        return np.asarray(self.inst.demand, dtype=float)[1:self.n + 1] / float(self.inst.capacity)

    def stab_dual_scale(self) -> np.ndarray:
        """Per-row dual scale: the singleton route cost 2 d_0i bounds pi_i."""
        return np.maximum(2.0 * np.asarray(self.inst.distance, dtype=float)[0, 1:self.n + 1], 1e-9)

    def stab_basis(self) -> np.ndarray:
        m = self.master
        return (np.asarray(m.model.getAttr("VBasis", m.y_vars)) == 0).astype(float)

    def stab_size_features(self):
        q = np.asarray(self.inst.demand, dtype=float)[1:self.n + 1]
        return self.n / 200.0, min(float(self.inst.capacity) / max(float(q.sum()), 1e-9), 1.0)

    def stab_result(self, status, certified, iterations, t0):
        m = self.master
        self.cg_secs = time.perf_counter() - t0
        if status == "master_failed":
            return CGResult(status, float("nan"), False, None, [], 0, iterations)
        if status in ("max_iter", "time_limit"):
            return CGResult(status, m.true_objective(), False, None, [], len(m.routes),
                            iterations, self.cg_secs, 0.0)
        lp_bound = m.true_objective()
        if not m.phase_one_done:
            return CGResult("infeasible_lp", lp_bound, certified, None, [], 0, iterations)
        if not self.solve_ip:
            return CGResult("lp_only", lp_bound, certified, None, [], len(m.routes),
                            iterations, self.cg_secs, 0.0)
        t_ip = time.perf_counter()
        st, ip_obj, chosen = m.solve_integer()
        self.ip_secs = time.perf_counter() - t_ip
        if st != GRB.OPTIMAL:
            return CGResult("infeasible_ip", lp_bound, certified, None, [], 0, iterations)
        routes = [r.nodes for r in chosen]
        return CGResult("optimal_over_columns" if certified else "heuristic_ub", lp_bound,
                        certified, ip_obj, routes, len(routes), iterations, self.cg_secs,
                        self.ip_secs)

    def _visit(self, nodes) -> np.ndarray:
        """Master coupling coefficients over customers 1..n for a 0-based node sequence.

        Counts visits, matching Route.visit_vector; identical to a 0/1 flag for every
        elementary route and correct for an ng-route that revisits.
        """
        v = np.zeros(self.n)
        for x in nodes:
            if 1 <= x <= self.n:
                v[x - 1] += 1.0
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

    def _pool_matrices(self):
        """(incidence, cost) for the whole column pool, built INCREMENTALLY.

        `master.routes` only ever grows, so a route's incidence row never changes once
        written. Rebuilding all of them every iteration is what made the guided arms ~3x slower
        than naive at n>=130 (naive never calls `_build_state` at all): at a 25k-column pool
        with n=200 that is 5M Python-level operations per iteration, which dwarfs both the
        master LP and the canonicalization QP (measured at 100-290 ms even for 33k columns).
        Appending only the new rows makes it O(new columns).

        The returned incidence is a READ-ONLY view of the cache -- every consumer copies it
        via `np.asarray(..., dtype=float)`, and the write flag turns an accidental in-place
        write into an error instead of silent cache corruption.
        """
        routes = self.master.routes
        P = len(routes)
        if self._inc_buf is None or self._inc_buf.shape[0] < P:
            cap = max(1024, 1 << (max(P, 1) - 1).bit_length())
            buf = np.zeros((cap, self.n), dtype=np.int16)
            cost = np.zeros(cap, dtype=float)
            if self._inc_buf is not None:
                buf[:self._pool_n] = self._inc_buf[:self._pool_n]
                cost[:self._pool_n] = self._cost_buf[:self._pool_n]
            self._inc_buf, self._cost_buf = buf, cost
        for j in range(self._pool_n, P):
            r = routes[j]
            self._inc_buf[j] = r.visit_vector(self.n)
            self._cost_buf[j] = r.cost
        self._pool_n = P
        view = self._inc_buf[:P]
        view.setflags(write=False)
        return view, self._cost_buf[:P]

    def _build_state(self, iteration: int, lam: np.ndarray, phase_one_done: bool):
        from ncp.recorder import CGState   # lazy: only when a strategy/recorder is active
        if self.master.routes:
            pool_inc, pool_cost = self._pool_matrices()
            pool_y = np.asarray(self.master.get_primal(), dtype=float)
        else:
            pool_inc = np.zeros((0, self.n), dtype=np.int16)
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
            inc = np.array([r.visit_vector(self.n) for r in added], dtype=np.int16)
            cost = np.array([r.cost for r in added], dtype=float)
            # Achieved reduced cost (most-negative-first ordering from the pricer); pad
            # defensively in case dedup dropped some priced routes.
            rc = np.asarray(red_costs[:len(added)], dtype=float)
            if len(rc) < len(added):
                rc = np.concatenate([rc, np.full(len(added) - len(rc), np.nan)])
        else:
            inc = np.zeros((0, self.n), dtype=np.int16)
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
        """Run CG; see `_solve`. Adds the race accounting to whatever result comes back."""
        self.race_saved = 0.0
        self.race_log = []
        self.it_light, self.t_light, self._n_stab_price = -1, -1.0, 0
        self.n_misprice = 0
        self._t_solve0 = time.perf_counter()
        self._ptag = "lam"
        result = self._solve()
        if self.trace is not None:
            self.trace.finish()
        result.it_light, result.t_light = int(self.it_light), float(self.t_light)
        result.race_saved = float(self.race_saved)
        result.n_race = len(self.race_log)
        result.n_misprice = int(self.n_misprice)
        result.cg_secs_par = (max(result.cg_secs - self.race_saved, 0.0)
                              if result.cg_secs > 0 else 0.0)
        return result

    def _solve(self) -> CGResult:
        if self.stabilizer is not None:
            return self.stabilizer.run(self)
        t_solve0 = time.perf_counter()
        for r in self._initial_routes():
            self.master.add_column(r)

        exact = False              # dominance escalation flag (heuristic -> exact)
        guide_done = False         # fallback_to_standard latch: guide exhausted -> standard
        proposal_done = False      # proposal_latch: CASE P exhausted -> plain CG at lambda
        prop_skip = 0              # iterations still to skip before retrying the proposal
        prop_cool = max(self.proposal_cooldown, 1) if self.proposal_backoff else 0
        pool_escalated = False     # proposal_pool_follow: pool already moved to exact
        lp_certified = False
        iteration = 0
        use_hooks = (self.dual_strategy is not None or self.recorder is not None
                     or self.proposal is not None)

        def _fail(status: str) -> CGResult:
            return CGResult(status, float("nan"), False, None, [], 0, iteration)

        while iteration < self.max_iter:
            if (self.cg_time_limit > 0 and time.perf_counter() - t_solve0 - self.race_saved
                    > self.cg_time_limit):
                self.cg_secs = time.perf_counter() - t_solve0
                self.logger.warning("Hit cg_time_limit=%.0fs after %d iterations.",
                                    self.cg_time_limit, iteration)
                return CGResult("time_limit", self.master.objective(), False, None, [],
                                len(self.master.routes), iteration, self.cg_secs, 0.0)
            iteration += 1
            if self.trace is not None:
                self.trace.begin()
            if exact and self.it_light < 0:        # first iteration that starts escalated
                self.it_light = iteration - 1
                self.t_light = time.perf_counter() - t_solve0 - self.race_saved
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
            t_st0 = time.perf_counter()
            state = self._build_state(iteration, pi, self.master.phase_one_done) \
                if use_hooks else None
            t_state = time.perf_counter() - t_st0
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

            if (self.proposal_pool_follow and exact and not pool_escalated
                    and self.proposal is not None):
                pool_escalated = True
                lvl = getattr(self.pricing, "exact_level", None)
                en = getattr(self, "enumerator", None)
                if lvl is not None and en is not None and getattr(en, "level", lvl) != lvl:
                    en.level = lvl
                    prop_skip = 0
                    prop_cool = max(self.proposal_cooldown, 1) if self.proposal_backoff else 0
                    self.logger.info("iter %3d | proposal pool escalated to %s",
                                     iteration, lvl)

            # =================================================================
            #  CASE P -- Algorithm 1: perturbed proposals from one enumeration.
            # =================================================================
            if self.proposal is not None and not proposal_done and prop_skip > 0:
                prop_skip -= 1                  # in cooldown: price at lambda directly
            elif (self.proposal is not None and not proposal_done
                  and self.proposal_misprice):
                # ===== Wentges mispricing sequence (PROPOSAL_SCHEDULES["misprice"]) =====
                M = self.proposal_misprice
                added, rc_hit, improving, n_calls_seq = [], None, False, 0
                for k in range(M):
                    f = 1.0 - k / float(M)          # 1, 1-1/M, ... ; alpha=0 is the lam call
                    if k and hasattr(self.proposal, "step_scale"):
                        self.proposal.step_scale(f)
                    routes_p, rc_p, n_calls, pinfo = self.proposal(pi, state)
                    if self.trace is not None:
                        self.trace.priced(routes_p, "q")
                    self.espprc_calls += n_calls
                    n_calls_seq += n_calls
                    new = list(self._absorb(routes_p))
                    added += new
                    if hasattr(self.proposal, "on_absorbed"):
                        self.proposal.on_absorbed(len(new))
                    # a hit must also ADD a column: a pool whose only "improving" column is
                    # already in the master (rc(lambda) ~ -1e-6 from the LP tolerance) would
                    # otherwise count as a hit forever and loop to max_iter without progress
                    improving = (bool(rc_p) and min(rc_p) < -self.reduced_cost_tol
                                 and len(new) > 0)
                    if improving:
                        rc_hit = rc_p
                        break
                    self.n_misprice += 1
                if hasattr(self.proposal, "step_reset"):
                    self.proposal.step_reset()
                if improving:
                    prop_cool = max(self.proposal_cooldown, 1) if self.proposal_backoff else 0
                    self.logger.info(
                        "iter %3d | MISPRICE-SEQ hit after %d call(s) | RMP_obj=%12.3f | "
                        "+%d cols (min rc %.4f)", iteration, n_calls_seq,
                        self.master.objective(), len(added), min(rc_hit))
                    self._record(state, pi, added, rc_hit, False, False, calls_before,
                                 _walls())
                    continue
                # the sequence ran out: alpha = 0, i.e. price at lambda. This is the call
                # plain CG would have made, and it both supplies a column and certifies.
                if self.proposal_backoff:
                    prop_skip = prop_cool
                    prop_cool = min(prop_cool * 2, self.proposal_backoff_max)
                lam_exact = exact or self.proposal_lambda_level == "exact"
                routes_b, rc_b, comp_b = self._price(pi, lam_exact)
                added += list(self._absorb(routes_b))
                if added:
                    self.logger.info(
                        "iter %3d | MISPRICE-SEQ -> lambda | RMP_obj=%12.3f | +%d cols",
                        iteration, self.master.objective(), len(added))
                    self._record(state, pi, added, rc_b, lam_exact, True, calls_before,
                                 _walls())
                    continue
                if not lam_exact:
                    exact = True            # heuristic empty -> the next at-lambda certifies
                    self.logger.info("iter %3d | MISPRICE-SEQ heuristic empty -> exact | "
                                     "RMP_obj=%12.3f", iteration, self.master.objective())
                    self._record(state, pi, [], rc_b, False, True, calls_before, _walls())
                    continue
                self.logger.info(
                    "iter %3d | MISPRICE-SEQ -> lambda | RMP_obj=%12.3f | no column%s",
                    iteration, self.master.objective(), "" if comp_b else " [TIMED OUT]")
                self._record(state, pi, [], rc_b, True, True, calls_before, _walls())
                lp_certified = comp_b
                break
            elif self.proposal is not None and not proposal_done and self.proposal_race:
                t_a0 = time.perf_counter()
                routes_p, rc_p, n_calls, pinfo = self.proposal(pi, state)
                if self.trace is not None:
                    self.trace.priced(routes_p, "q")
                t_a = time.perf_counter() - t_a0 + t_state      # state + GNN + QP + pool
                self.espprc_calls += n_calls
                lam_exact = exact or self.proposal_lambda_level == "exact"
                t_b0 = time.perf_counter()
                routes_b, rc_b, comp_b = self._price(pi, lam_exact)
                t_b = time.perf_counter() - t_b0
                improving = bool(rc_p) and min(rc_p) < -self.reduced_cost_tol
                added = list(self._absorb(routes_p))
                n_new_p = len(added)
                if hasattr(self.proposal, "on_absorbed"):
                    self.proposal.on_absorbed(n_new_p)
                hit = improving if self.proposal_race_rule == "improving" else n_new_p > 0
                if hit:
                    t_par, use_lam = t_a, (t_b <= t_a)
                else:
                    t_par, use_lam = max(t_a, t_b), True
                self.race_saved += (t_a + t_b) - t_par
                self.race_log.append((iteration, t_a, t_b, t_par, improving, use_lam,
                                      n_new_p, lam_exact, pool_escalated))
                if use_lam:
                    added += list(self._absorb(routes_b))
                if self.proposal_backoff:
                    if hit:
                        prop_cool = max(self.proposal_cooldown, 1)
                    else:
                        prop_skip = prop_cool
                        prop_cool = min(prop_cool * 2, self.proposal_backoff_max)
                # Certify only from a lambda result the parallel run would actually have:
                # under rule "new" a cancelled lambda call (use_lam False) was never seen.
                if use_lam and not improving and not routes_b and not lam_exact:
                    # ytilde and heuristic lambda both empty: escalate; the next at-lambda
                    # call (a cooldown round under backoff) is exact and certifies
                    exact = True
                    self.logger.info("iter %3d | RACE heuristic lambda empty -> exact | "
                                     "RMP_obj=%12.3f", iteration, self.master.objective())
                    self._record(state, pi, added, rc_b, False, True, calls_before, _walls())
                    continue
                if use_lam and not improving and not routes_b:
                    # nothing negative at lambda: the LP is optimal, and ytilde's columns
                    # (none of them improving) cannot change that
                    self.logger.info("iter %3d | RACE no improving column | RMP_obj=%12.3f%s",
                                     iteration, self.master.objective(),
                                     "" if comp_b else " [TIMED OUT]")
                    self._record(state, pi, added, rc_b, True, True, calls_before, _walls())
                    lp_certified = comp_b
                    break
                self.logger.info(
                    "iter %3d | RACE yt=%.3fs lam=%.3fs par=%.3fs improving=%s lam_used=%s "
                    "| RMP_obj=%12.3f | +%d cols", iteration, t_a, t_b, t_par, improving,
                    use_lam, self.master.objective(), len(added))
                self._record(state, pi, added, rc_p if improving else rc_b,
                             not improving, not improving, calls_before, _walls())
                continue
            elif self.proposal is not None and not proposal_done:
                routes_p, rc_p, n_calls, pinfo = self.proposal(pi, state)
                if self.trace is not None:
                    self.trace.priced(routes_p, "q")
                self.espprc_calls += n_calls        # the enumeration IS a pricing call
                added = self._absorb(routes_p)
                if hasattr(self.proposal, "on_absorbed"):
                    self.proposal.on_absorbed(len(added))
                if added:
                    prop_cool = max(self.proposal_cooldown, 1) if self.proposal_backoff else 0
                    self.logger.info(
                        "iter %3d | PROPOSE pool=%-4d admitted=%-3d | RMP_obj=%12.3f | "
                        "+%d cols (min rc %.4f)", iteration, pinfo.get("n_pool", 0),
                        pinfo.get("n_admitted", 0), self.master.objective(),
                        len(added), min(rc_p))
                    self._record(state, pi, added, rc_p, False, False, calls_before, _walls())
                    continue
                # No proposal accepted -> the call plain CG would have made anyway, which
                # both supplies a column and certifies when it finds none.
                if self.proposal_latch:
                    proposal_done = True        # never pay for a ytilde pool again
                elif self.proposal_backoff:
                    prop_skip = prop_cool
                    prop_cool = min(prop_cool * 2, self.proposal_backoff_max)
                elif self.proposal_cooldown > 0:
                    prop_skip = self.proposal_cooldown
                lam_exact = exact or self.proposal_lambda_level == "exact"
                routes_b, rc_b, comp_b = self._price(pi, lam_exact)
                added = self._absorb(routes_b)
                if added:
                    self.logger.info(
                        "iter %3d | FALLBACK @lambda   | RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                        iteration, self.master.objective(), len(added), min(rc_b))
                    self._record(state, pi, added, rc_b, lam_exact, True, calls_before,
                                 _walls())
                    continue
                if not lam_exact:
                    exact = True                # heuristic empty -> exact certifies next
                    self.logger.info("iter %3d | FALLBACK heuristic empty -> exact | "
                                     "RMP_obj=%12.3f", iteration, self.master.objective())
                    self._record(state, pi, [], rc_b, False, True, calls_before, _walls())
                    continue
                self.logger.info(
                    "iter %3d | FALLBACK @lambda   | RMP_obj=%12.3f | no column%s",
                    iteration, self.master.objective(), "" if comp_b else " [TIMED OUT]")
                self._record(state, pi, [], rc_b, True, True, calls_before, _walls())
                lp_certified = comp_b
                break

            # =================================================================
            #  GUIDE PHASE (fallback_to_standard) — q used as a heuristic-only guide.
            #  On the first stall, latch onto standard CG (fall through to CASE A at
            #  lambda); never run the expensive exact-at-q / exact-backstop tail.
            # =================================================================
            if self.fallback_to_standard and not is_identity:
                routes_q, rc_q, _comp_q = self._price_q(q, False)        # heuristic at q only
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
            routes_q, rc_q, comp_q = self._price_q(q, exact)

            # 1a) recheck those columns at the TRUE dual. If not one of them improves the
            #     RMP, the guide has nothing left to offer at this state: absorb them
            #     (already paid for) and go price at lambda instead of burning the
            #     iteration. rc_lambda = rc_q + a_r . (q - lambda).
            guide_stalled = False
            if self.guide_lambda_test and routes_q:
                inc = np.array([self._visit(r) for r in routes_q], dtype=float)
                rc_lam_chk = np.asarray(rc_q, dtype=float) + inc @ (q - pi)
                if float(rc_lam_chk.min()) >= -self.reduced_cost_tol:
                    guide_stalled = True
                    if self.guide_absorb_on_stall:
                        self._absorb(routes_q)
                    if self.guide_latch:
                        guide_done = True
                    self.logger.info(
                        "iter %3d | GUIDE stalled at lambda (best rc_lam %.4f) -> price @lambda",
                        iteration, float(rc_lam_chk.min()))

            added, rc_q = ([], rc_q) if guide_stalled else _absorb_selected(routes_q, rc_q)
            if added:
                self.logger.info(
                    "iter %3d | GUIDE exact_dom=%-5s | RMP_obj=%12.3f | +%d cols (min rc %.4f)",
                    iteration, exact, self.master.objective(), len(added), min(rc_q))
                self._record(state, q, added, rc_q, exact, False, calls_before, _walls())
                continue

            # 2) guide stalled on heuristic dominance -> escalate the guide first (cheap).
            #    Skipped when the lambda recheck already proved the guide has nothing: the
            #    issue there is not dominance depth, it is that q's columns do not improve.
            if not exact and not guide_stalled:
                exact = True
                routes_qx, rc_qx, comp_qx = self._price_q(q, True)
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
            self.cg_secs = time.perf_counter() - t_solve0
            return CGResult("max_iter", self.master.objective(), False, None, [],
                            len(self.master.routes), iteration, self.cg_secs, 0.0)

        lp_bound = self.master.objective()
        if not self.master.phase_one_done:
            self.logger.warning("CG stopped but artificials are still positive: "
                                "instance is infeasible (cannot cover all customers).")
            result = CGResult("infeasible_lp", lp_bound, lp_certified, None, [], 0, iteration)
            if self.recorder is not None:
                self.recorder.finalize(result)
            return result

        self.cg_secs = time.perf_counter() - t_solve0
        if not self.solve_ip:
            result = CGResult("lp_only", lp_bound, lp_certified, None, [],
                              len(self.master.routes), iteration, self.cg_secs, 0.0)
            if self.recorder is not None:
                self.recorder.finalize(result)
            return result

        t_ip = time.perf_counter()
        status, ip_obj, chosen = self.master.solve_integer()
        self.ip_secs = time.perf_counter() - t_ip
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
            cg_secs=self.cg_secs,
            ip_secs=self.ip_secs,
        )
        if self.recorder is not None:
            self.recorder.finalize(result)
        return result
