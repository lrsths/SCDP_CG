"""Per-component wall-clock accounting for one CG run (same buckets as
scripts/probe_time_breakdown.py, packaged for the evaluation scripts).

    rmp        MasterProblem.solve_lp of this solver
    pp_anchor  ColumnGeneration._price: pricing at the RMP dual (plain CG, fallback, race)
    pp_query   the proposal's pool build at the query price (PerturbedProposal.en.enumerate)
    pp_light   the same pricing seconds as pp_anchor + pp_query, but split by the LADDER RUNG
    pp_exact   the call was made at: under `routeopt_light` the heuristic rung is RouteOpt's
               LIGHT (keep 30, no dominance) and the exact rung is EXACT (cap 1000), the one
               that certifies. A proposal that builds its own pool bypasses `_price` and so
               has no rung; there pp_light + pp_exact falls short of pp_anchor + pp_query.
    qp         ncp.dual_canon.min_norm_dual: the minimum-norm anchor
    strategy   PredictorStrategy.__call__ (QP + featurisation + network forward)
    gnn        strategy - qp: featurisation and forward pass of the network
    model      a stabilization baseline's own model via `add("model", dt)` (B2 / B3
               predictor, IPS face LPs); record()'s gnn_secs = network + model

Usage: `t = CGTimer(); run_ppp(..., on_solver=t.attach); rec = t.record()`.
Instance-level wrappers die with the solver; the three module/class-level ones are
installed once per process and read through a per-run accumulator.
"""
import time
from collections import defaultdict

_ACC = None            # accumulator of the run currently attached, or None
_GLOBAL_DONE = False


def _add(key, dt):
    if _ACC is not None:
        _ACC["t"][key] += dt
        _ACC["n"][key] += 1


def add(key, dt):
    """Public entry for components outside the patched classes (baseline controllers)."""
    _add(key, dt)


def _install_globals():
    global _GLOBAL_DONE
    if _GLOBAL_DONE:
        return
    import ncp.dual_canon as dc
    from ppp.model import PredictorStrategy

    orig_qp = dc.min_norm_dual

    def qp(*a, **k):
        t0 = time.perf_counter()
        try:
            return orig_qp(*a, **k)
        finally:
            _add("qp", time.perf_counter() - t0)
    dc.min_norm_dual = qp          # imported inside the function at call time

    orig_call = PredictorStrategy.__call__

    def call(self, *a, **k):       # dunder: must be patched on the class
        t0 = time.perf_counter()
        try:
            return orig_call(self, *a, **k)
        finally:
            _add("strategy", time.perf_counter() - t0)
    PredictorStrategy.__call__ = call
    _GLOBAL_DONE = True


class _TimedEnum:
    """Proxy given to the proposal only, so pool builds at the query price are counted
    apart from pricing at the anchor even when both use the same backend object."""

    def __init__(self, en):
        self._en = en

    def __getattr__(self, k):
        return getattr(self._en, k)

    def enumerate(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return self._en.enumerate(*a, **k)
        finally:
            _add("pp_query", time.perf_counter() - t0)


class CGTimer:
    def __init__(self):
        self.acc = {"t": defaultdict(float), "n": defaultdict(int)}

    def attach(self, cg):
        global _ACC
        _install_globals()
        _ACC = self.acc

        def wrap(obj, name, key):
            fn = getattr(obj, name)

            def w(*a, **k):
                t0 = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    _add(key, time.perf_counter() - t0)
            setattr(obj, name, w)

        wrap(cg.master, "solve_lp", "rmp")
        # a call tagged "q" (a baseline's stabilized / interior point, or a legacy guide
        # call at q) is query pricing; everything else prices at the RMP dual
        fn_price = cg._price

        def price(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn_price(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                _add("pp_query" if getattr(cg, "_ptag", "lam") == "q" else "pp_anchor", dt)
                exact_dom = a[1] if len(a) > 1 else k.get("exact_dom")
                _add("pp_exact" if exact_dom else "pp_light", dt)
        cg._price = price
        if getattr(cg, "proposal", None) is not None and hasattr(cg.proposal, "en"):
            cg.proposal.en = _TimedEnum(cg.proposal.en)

    def record(self):
        global _ACC
        _ACC = None
        t, n = self.acc["t"], self.acc["n"]
        return {
            "rmp_secs": t["rmp"], "n_rmp": n["rmp"],
            "pp_anchor_secs": t["pp_anchor"], "n_pp_anchor": n["pp_anchor"],
            "pp_query_secs": t["pp_query"], "n_pp_query": n["pp_query"],
            "pp_light_secs": t["pp_light"], "n_pp_light": n["pp_light"],
            "pp_exact_secs": t["pp_exact"], "n_pp_exact": n["pp_exact"],
            "qp_secs": t["qp"], "n_qp": n["qp"],
            # gnn_secs keeps its old meaning (network + any baseline model); model_secs is
            # the baseline-model part alone (B2/B3 predictor, IPS face LPs)
            "gnn_secs": max(t["strategy"] - t["qp"], 0.0) + t["gnn"] + t["model"],
            "n_gnn": n["strategy"] + n["gnn"] + n["model"],
            "model_secs": t["model"], "n_model": n["model"],
        }
