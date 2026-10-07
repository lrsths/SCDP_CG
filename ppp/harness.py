"""Run one CG solve through the ppp driver, with Algorithm 1 optionally enabled.

Mirrors `ncp.harness.run_method` so the same `TrajectoryRecorder` / `ncp.metrics` path
produces the numbers, and ppp arms land in the same table as every earlier result.
"""

import logging
from typing import Optional


def run_ppp(inst, jl, *, proposal=None, dual_strategy=None, batch_selector=None,
            recorder=None, logger: Optional[logging.Logger] = None,
            max_neg_routes: int = 50, pricing_time_limit: float = 0.0, big_m: float = 1e4,
            max_iter: int = 10000, pricer: str = "julia", astar_max_expansions: int = 300_000,
            astar_dominance: int = 0, ng_size: int = 0, solve_ip: bool = True,
            seed_savings: bool = False,
            guide_lambda_test: bool = False,
            guide_latch: bool = False,
            schedule: str = "race4",
            cg_time_limit: float = 0.0,
            stabilizer=None,
            on_solver=None):
    """Return (CGResult, espprc_calls). `proposal=None` reproduces plain CG exactly.

    `schedule` names a `PROPOSAL_SCHEDULES` entry and only matters when `proposal` is set:
    "race4" (default, the measured best), "keepall4", or "sequential" (pre-2026-09, needed
    to reproduce archived tables). Under "race4" report `CGResult.cg_secs_par`.
    """
    from ppp.cg import ColumnGeneration, PROPOSAL_SCHEDULES
    solver = ColumnGeneration(
        inst, jl, big_m=big_m, max_neg_routes=max_neg_routes, max_iter=max_iter,
        pricing_time_limit=pricing_time_limit, logger=logger,
        dual_strategy=dual_strategy, batch_selector=batch_selector, recorder=recorder,
        proposal=proposal, pricer=pricer, astar_max_expansions=astar_max_expansions,
        astar_dominance=astar_dominance, ng_size=ng_size, solve_ip=solve_ip,
        seed_savings=seed_savings,
        guide_lambda_test=guide_lambda_test, guide_latch=guide_latch,
        cg_time_limit=cg_time_limit, stabilizer=stabilizer,
        **PROPOSAL_SCHEDULES[schedule],
    )
    if on_solver is not None:
        on_solver(solver)          # e.g. install per-component timers (ppp/timing.py)
    try:
        result = solver.solve()
        return result, solver.espprc_calls
    finally:
        # The RouteOpt pricer owns a subprocess holding ~1.5 GB; a sweep over hundreds of
        # instances must not accumulate them.
        close = getattr(solver.pricing, "close", None)
        if close is not None:
            close()
