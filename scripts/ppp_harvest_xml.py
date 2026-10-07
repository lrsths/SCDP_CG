"""Harvest RMP states from XML100 instances under EXACT (hybrid) pricing.

One shard per instance so the run is resumable and parallel. Each state carries everything
both encoders need: the geometric encoder wants coords/demand/capacity, the bipartite
encoder wants the pool itself (A_disc, c_disc, pool_y) joined to the rows.

Only states priced in the EXACT regime are kept (`exact_only`): the point of this line is
that the learned component never sees a heuristic pricing law, which is the assumption the
perturbed-pricing theory rests on.
"""
import argparse, glob, logging, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvrp_cg.instance import read_instance
from ppp.jl import boot_julia
from ppp.harness import run_ppp

LOG = logging.getLogger("ppp.harvest")


class Capture:
    """A dual_strategy that records the state and perturbs nothing (returns None).

    The recorded anchor is the MIN-NORM point of the optimal dual FACE, not the vertex the
    simplex happened to return. Measured on this line: the face has dimension ~25 out of
    n=35 and is degenerate on 100% of states, with the min-norm point sitting 0.71*||lam||
    away from Gurobi's vertex. Perturbing around an arbitrary vertex of a 25-dimensional
    face means the anchor -- and therefore the training target -- is not even well defined.
    `lam0_raw` is kept so the choice stays ablatable.
    """

    def __init__(self, solver_ref, exact_only=True, canon=True, save_paths=False):
        self.states = []
        self.ref = solver_ref
        self.exact_only = exact_only
        self.canon = canon
        # save_paths: also keep the node sequence of every RMP column (row-aligned with
        # A_disc). The arc representation z_x needs it, so the restricted-family and
        # explicit-step ablations of the SCDP study (scripts/scdp_*) cannot run without it.
        self.save_paths = save_paths

    def __call__(self, lam, state):
        if state is None or not state.phase_one_done:
            return None
        pr = self.ref.get("pricing")
        if self.exact_only and pr is not None and getattr(pr, "last", {}).get("mode") == "heur":
            return None                      # skip states the heuristic had to rescue
        lam = np.asarray(lam, dtype=float)
        A = np.asarray(state.pool_incidence, dtype=float)
        lam_c = lam
        if self.canon:
            from ncp.dual_canon import min_norm_dual
            lam_c, _d = min_norm_dual(lam, A, np.asarray(state.pool_cost, dtype=float),
                                      np.asarray(state.pool_y, dtype=float), nonneg=True)
        self.states.append(dict(
            lam0=np.asarray(lam_c, dtype=float),
            lam0_raw=lam,
            A_disc=np.asarray(state.pool_incidence, dtype=np.int8),
            c_disc=np.asarray(state.pool_cost, dtype=float),
            pool_y=np.asarray(state.pool_y, dtype=float),
            iteration=int(state.iteration)))
        if self.save_paths:
            self.states[-1]["rmp_obj"] = float(state.rmp_obj)
            routes = self.ref["master"].routes
            assert len(routes) == A.shape[0]
            self.states[-1]["paths"] = [list(map(int, r.nodes)) for r in routes]
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="artifacts/instances_xml100/train")
    ap.add_argument("--out", default="artifacts/states/xml100_train")
    ap.add_argument("--per-instance", type=int, default=8)
    ap.add_argument("--no-canon", action="store_true")
    # One harvest per pricer RUNG. The states are RMP snapshots off a CG trajectory, and
    # the trajectory is the pricer's: an ng rung visits different masters (and more of
    # them) than an elementary one, so training a rung on another rung's states would
    # break the train=deploy alignment the diagonal is built to measure.
    ap.add_argument("--pricer", default="hybrid",
                    choices=["hybrid", "julia", "astar",
                             "routeopt_exact", "routeopt_heavy", "routeopt_light"])
    ap.add_argument("--astar-dominance", type=int, default=0, choices=[0, 1, 2],
                    dest="astar_dominance")
    # A stuck instance loops with up to 2x pricing_time_limit per iteration, so max_iter is
    # the only real wall bound. 2000 x 60 s = 33 HOURS: 15 ars=2 instances hung for 13.5 h on
    # the first run before being killed. A CG needing >300 iterations at n=100 is one this
    # line cannot afford anyway; its states are still kept, just flagged uncertified.
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--pricing-time-limit", type=float, default=30.0)
    ap.add_argument("--max-expansions", type=int, default=300_000)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    # DAgger: harvest along the trajectory the DEPLOYED GUIDE visits instead of plain CG's.
    # The guide drives CG as the proposal while `Capture` (a no-op dual_strategy) records
    # the states, so the distribution matches deployment.
    ap.add_argument("--guide", default="", help="checkpoint to drive CG with (DAgger round)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--anchor", default="raw", choices=["canon", "raw"],
                    help="dual the driving guide is anchored at (its cfg wins if trained raw)")
    ap.add_argument("--schedule", default="race4",
                    choices=["race4", "race4L", "keepall4", "sequential",
                             "misprice", "misprice_nb"])
    ap.add_argument("--accept", default="all", choices=["all", "lambda", "proposal"])
    ap.add_argument("--M", type=int, default=50)
    ap.add_argument("--save-paths", action="store_true", dest="save_paths")
    args = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    shard_dir = os.path.join(args.out, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.instances, "*.vrp")))
    if args.limit:
        files = files[:args.limit]
    if args.nproc > 1:
        files = [f for k, f in enumerate(files) if k % args.nproc == args.phase]
    todo = [f for f in files
            if not os.path.exists(os.path.join(shard_dir,
                                               os.path.basename(f)[:-4] + ".pt"))]
    LOG.info("%d instances to harvest (of %d assigned)", len(todo), len(files))
    if not todo:
        return
    # RouteOpt pricers (R3/R4) never touch Julia: only the A*/labeling pricers need it
    jl = None if args.pricer.startswith("routeopt") else boot_julia(LOG)
    for f in todo:
        inst = read_instance(f)
        ref = {}
        cap = Capture(ref, canon=not args.no_canon, save_paths=args.save_paths)
        t0 = time.time()
        from ppp.cg import ColumnGeneration, PROPOSAL_SCHEDULES
        kw = {}
        if args.guide:
            from ppp.model import PredictorStrategy
            from ppp.strategy import PerturbedProposal
            strat = PredictorStrategy(args.guide, scale=args.alpha,
                                      canon_dual=(False if args.anchor == "raw" else None))
            kw = dict(proposal=PerturbedProposal(dual_strategy=strat, mode="kbest",
                                                 accept=args.accept, tau=0.0, M=args.M,
                                                 L=args.M, J=1,
                                                 max_expansions=args.max_expansions),
                      **PROPOSAL_SCHEDULES[args.schedule])
        slv = ColumnGeneration(inst, jl, big_m=1e4, max_neg_routes=args.M,
                               max_iter=args.max_iter,
                               pricing_time_limit=args.pricing_time_limit,
                               logger=LOG, dual_strategy=cap, pricer=args.pricer,
                               seed_savings=True, astar_max_expansions=args.max_expansions,
                               astar_dominance=args.astar_dominance, **kw)
        ref["pricing"] = slv.pricing
        ref["master"] = slv.master
        try:
            res = slv.solve()
        finally:
            # The RouteOpt pricer owns a subprocess holding ~1.5 GB; harvesting hundreds of
            # instances in one process must not accumulate them.
            close = getattr(slv.pricing, "close", None)
            if close is not None:
                close()
        st = cap.states
        if st and args.per_instance <= 0:        # keep EVERY state (SCDP theory bench)
            pass
        elif st:                                 # spread evenly over the trajectory
            k = min(args.per_instance, len(st))
            idx = [int(round(i * (len(st) - 1) / max(k - 1, 1))) for i in range(k)]
            st = [st[i] for i in sorted(set(idx))]
        n = int(inst.num_customers)
        for s in st:
            s.update(instance=inst.name, n=n,
                     coords=np.asarray(inst.coords, dtype=float),
                     demand=np.asarray(inst.demand[1:n + 1], dtype=float),
                     capacity=float(inst.capacity), fleet_hint=int(inst.fleet_hint))
        torch.save({"states": st, "iters": res.iterations, "certified": res.lp_certified,
                    "lp": res.lp_bound, "secs": time.time() - t0,
                    "exact_frac": getattr(slv.pricing, "exact_frac", 1.0)},
                   os.path.join(shard_dir, os.path.basename(f)[:-4] + ".pt"))
        LOG.info("%s: %d states, %d iters, cert=%s, exact_frac=%.2f, %.0fs",
                 inst.name, len(st), res.iterations, res.lp_certified,
                 getattr(slv.pricing, "exact_frac", 1.0), time.time() - t0)


if __name__ == "__main__":
    main()
