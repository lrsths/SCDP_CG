"""Deployment comparison on XML100 under EXACT (hybrid) pricing.

naive CG vs the learned guides. Every arm uses the same hybrid pricer, so the certificate
is exact in all of them and `lp` must agree across arms -- a mismatch means a bug, not a
tuning difference. Sharded per instance, resumable, `--nproc/--phase` for parallelism.
"""
import argparse, glob, json, logging, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvrp_cg.instance import read_instance
from ppp.jl import boot_julia
from ppp.harness import run_ppp
from ppp.model import PredictorStrategy
from ppp.strategy import PerturbedProposal

LOG = logging.getLogger("ppp.evalxml")
EX_MORE = 75


def build_arms(args):
    # "naive" = the NEW pipeline (hybrid pricer + Clarke-Wright seeding).
    # "naive_old" = the ORIGINAL one (julia labeling, singleton seeding only), which is
    # bit-identical to cvrp_cg. Having both makes it possible to say how much of a guide's
    # reported gain is the guide and how much is a weaker baseline.
    if args.m_sweep:
        arms = {}
        for m in [int(x) for x in args.m_sweep.split(",")]:
            arms[f"naive-M{m}"] = ("NAIVE_M", m)
            for spec in args.ckpt:
                name, path = spec.split("=", 1)
                if os.path.exists(path):
                    for a in [float(x) for x in args.alphas.split(",")]:
                        arms[f"{name}-a{a:g}-M{m}"] = (path, a, m)
        return arms
    # --no-naive: measure the guides alone. Needed when the BASELINE is what fails to
    # converge -- on X-n181-k23 and X-n200-k36 the naive arm ran 43 h without finishing
    # while the guided arm on the one instance that got past it took ~1 h. A shard is only
    # written once every arm returns, so without this the guide's number is unobtainable
    # precisely on the instances where it matters most.
    if args.stall_sweep:
        arms = {} if args.no_naive else {"naive": None}
        for spec in args.ckpt:
            name, path = spec.split("=", 1)
            if not os.path.exists(path.removesuffix("@raw")):
                continue
            for a in [float(x) for x in args.alphas.split(",")]:
                for tag in args.stall_sweep.split(","):
                    arms[f"{name}-a{a:g}-{tag}"] = (path, a, "STALL", tag)
        return arms
    if args.l_sweep:
        arms = {} if args.no_naive else {"naive": None}
        for spec in args.ckpt:
            name, path = spec.split("=", 1)
            if not os.path.exists(path.removesuffix("@raw")):
                continue
            for a in [float(x) for x in args.alphas.split(",")]:
                for L in [int(x) for x in args.l_sweep.split(",")]:
                    arms[f"{name}-a{a:g}-L{L}"] = (path, a, "L", L)
        return arms
    arms = {} if args.no_naive else {"naive": None}
    if args.baseline_old:
        arms["naive_old"] = "OLD"
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        if not os.path.exists(path.removesuffix("@raw")):
            print(f"  (skip {name}: {path} missing)")
            continue
        for a in [float(x) for x in args.alphas.split(",")]:
            arms[f"{name}-a{a:g}"] = (path, a)
    for spec in args.baseline:
        name, rest = spec.split("=", 1)
        kind, _, opt = rest.partition(":")
        opts = {}
        for tok in filter(None, opt.split(",")):
            k, _, v = tok.partition("=")
            opts[k] = v if v else True
        arms[name] = ("BASELINE", kind, opts)
    return arms


_LOADED = {}


def _stall_kw(opts):
    return {"stall_k": int(opts.get("stall", 0)),
            "stall_tol": float(opts.get("stalltol", 1e-4))}


def make_baseline(kind, opts, M, accept, max_expansions):
    """Stabilization baselines (ppp/baselines, ppp/baselines/stabilized.py), built fresh per run.

    qp                                   min-norm dual as the query price (proposal path)
    pessoa[:dir][,alpha=A]               B1; alpha=A freezes alpha (A=0: identity check)
    dumerle:ckpt=P,eps0=E[,center=prev]  B2; eps0=0 never enables the box (identity check)
    rlscg:ckpt=P,b2=P[,action=I]         B3; action=I forces one action (I=0: identity)
    ascg:ckpt=P[,eps0=1,rule=gap,cut=0.01]  B3 Shen et al. (ICML 2024) ASCG: fixed predicted
                                         center, eps = relative Lagrangian gap after each call
    ips[:dirs=10,seed=0]                 IPS (Rousseau et al. 2007): price at the average of
                                         2*dirs vertices of the optimal dual face
    pdcgm[:D=10,epsmax=0.5,delta=1e-6]   PDCGM (Gondzio et al. 2013): price at a barrier
                                         (no crossover) eps-optimal dual, eps = min(epsmax, gap/D)
    [,stall=K,stalltol=T] on dumerle/guidebox: also halve eps after K iterations without a
    new best penalized objective (relative T, default 1e-4); off by default
    Returns (proposal, stabilizer).
    """
    if kind == "qp":
        from ppp.baselines.canon_only import CanonOnlyStrategy
        return PerturbedProposal(dual_strategy=CanonOnlyStrategy(), mode="kbest",
                                 accept=accept, tau=0.0, M=M, L=M, J=1,
                                 max_expansions=max_expansions), None
    if kind == "scdp_online":
        # no amortization (SCDP study): solve q_t* = argmin l_t at EVERY iteration and query
        # there under the same Algorithm-1 admission; the solve's pricing is charged to CG
        from ppp.scdp import SCDPOnline
        return PerturbedProposal(dual_strategy=SCDPOnline(lam_rel=float(opts.get("lam", 1.0)),
                                                          tau=float(opts.get("tau", 4.0)),
                                                          J=int(opts.get("J", 512))),
                                 mode="kbest", accept=accept, tau=0.0, M=M, L=M, J=1,
                                 max_expansions=max_expansions), None
    if kind == "pessoa":
        from ppp.baselines.stabilized import PessoaSmoothing
        a = opts.get("alpha")
        return None, PessoaSmoothing(directional=bool(opts.get("dir")),
                                     alpha_fixed=None if a is None else float(a))
    if kind == "guidebox":
        # B2's penalized master with OUR learned price as the center (ppp/baselines/guide_center.py)
        from ppp.baselines.stabilized import BoxPenaltyLoop
        from ppp.baselines.guide_center import GuideCenter
        key = ("gc", opts["ckpt"], opts.get("alpha", "1"))
        if key not in _LOADED:
            _LOADED[key] = GuideCenter(opts["ckpt"], scale=float(opts.get("alpha", 1.0)))
        diag = None
        if opts.get("diag"):
            from ppp.baselines.guide_center import BoxDiagnostics
            diag = BoxDiagnostics(every=int(opts["diag"]),
                                  plain_every=int(opts.get("plain", 0) or 0))
        # ctrl=TARGET turns the centre's step into an adm(lambda) controller (ctrlevery=k
        # samples the unpenalized dual every k penalized calls). Mutually exclusive with diag,
        # since both occupy the loop's single diag_fn slot.
        if opts.get("ctrl"):
            from ppp.baselines.guide_center import CentreAlphaController
            diag = CentreAlphaController(_LOADED[key], target=float(opts["ctrl"]),
                                         every=int(opts.get("ctrlevery", 5)),
                                         gain=float(opts.get("ctrlgain", 0.25)),
                                         hi=float(opts.get("ctrlhi", 8.0)))
        rc = opts.get("recenter", False)
        rc = "lag" if rc == "lag" else bool(rc)
        # rule/cut expose ASCG's adaptive width on OUR centre: eps = -K c*/(b'pi) after every
        # call instead of du Merle's halve-on-failure. It is scale-free, so it tracks the
        # column cap by itself, and it cannot get stuck the way a halving schedule can (the
        # centre-above-the-dual failure needs the stall rule; this one does not).
        # only pass epsmin when the caller set it, so the class default (1/8 since
        # 2026-09-21) is what an unqualified `guidebox:` gets
        _emf = {"eps_min_frac": float(opts["epsmin"])} if "epsmin" in opts else {}
        return None, BoxPenaltyLoop(_LOADED[key], eps0=float(opts.get("eps0", 0.1)), **_emf,
                                    recenter=rc, diag_fn=diag,
                                    eps_rule=opts.get("rule", "halve"),
                                    eps_cut=float(opts.get("cut", 0.01)),
                                    adm_target=float(opts.get("admtarget", 0.85)),
                                    adm_gain=float(opts.get("admgain", 0.25)),
                                    adm_every=int(opts.get("admevery", 5)),
                                    **_stall_kw(opts))
    if kind == "dumerle":
        from ppp.baselines.stabilized import BoxPenaltyLoop
        center = opts.get("center", "pred")
        fn = None
        if center == "pred" and "ckpt" in opts:
            from ppp.baselines.dual_predictor import SparseDualPredictor
            if opts["ckpt"] not in _LOADED:        # loaded once per process, outside CG time
                _LOADED[opts["ckpt"]] = SparseDualPredictor(opts["ckpt"])
            fn = _LOADED[opts["ckpt"]]
        return None, BoxPenaltyLoop(fn, eps0=float(opts.get("eps0", 0.01)), center=center,
                                    **_stall_kw(opts))
    if kind == "ascg":
        from ppp.baselines.stabilized import BoxPenaltyLoop
        from ppp.baselines.dual_predictor import SparseDualPredictor
        if opts["ckpt"] not in _LOADED:
            _LOADED[opts["ckpt"]] = SparseDualPredictor(opts["ckpt"])
        return None, BoxPenaltyLoop(_LOADED[opts["ckpt"]], eps0=float(opts.get("eps0", 1.0)),
                                    eps_rule=opts.get("rule", "gap"),
                                    eps_cut=float(opts.get("cut", 0.01)))
    if kind == "ips":
        from ppp.baselines.stabilized import InteriorPointLoop
        return None, InteriorPointLoop(n_dirs=int(opts.get("dirs", 10)),
                                       seed=int(opts.get("seed", 0)))
    if kind == "pdcgm":
        from ppp.baselines.stabilized import PrimalDualLoop
        return None, PrimalDualLoop(D=float(opts.get("D", 10.0)),
                                    eps_max=float(opts.get("epsmax", 0.5)),
                                    delta=float(opts.get("delta", 1e-6)))
    if kind == "rlscg":
        from ppp.baselines.rlscg import RLSCGLoop
        return None, RLSCGLoop.load(opts["ckpt"], b2=opts.get("b2"),
                                    force_action=opts.get("action"))
    raise ValueError(f"unknown baseline {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="artifacts/instances_xml100/test")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=PATH")
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--baseline", action="append", default=[],
                    help="NAME=KIND[:opts] stabilization baseline arm; see make_baseline")
    # HOW the guide is deployed matters more than the guide. At n=35, the same price gave
    # +148.6% / -52.7% / -67.9% under caseb / gated / proposal respectively, because plain
    # CASE B keeps on rc(q)<0 with no rc(lambda) recheck and therefore does not terminate:
    # rc(q)<0 columns still exist in bulk after the LP is already optimal.
    ap.add_argument("--deploy", default="proposal",
                    choices=["caseb", "gated", "proposal"])
    ap.add_argument("--M", type=int, default=50)
    ap.add_argument("--accept", default="all", choices=["all", "lambda", "proposal"],
                    help="proposal admission. 'all' (default) keeps every pooled column; "
                         "'lambda' is Algorithm 1 as written and what every table before "
                         "2026-09 used")
    ap.add_argument("--schedule", default="misprice",
                    choices=["misprice", "misprice2", "misprice_nb", "race4", "race4L", "keepall4",
                             "sequential"],
                    help="proposal schedule (ppp/cg/solver.py PROPOSAL_SCHEDULES). "
                         "'misprice' (default since 2026-09-21) is Wentges' mispricing "
                         "sequence: ONE server, one query call per iteration, retract to "
                         "lambda only when the pool holds nothing with rc(lambda) < 0. "
                         "'race4' SIMULATES ytilde||lambda on TWO servers and is no longer "
                         "reported; 'sequential' + --accept lambda reproduces the archived "
                         "tables")
    ap.add_argument("--baseline-old", action="store_true", dest="baseline_old")
    # Sweep the per-iteration column budget. BOTH arms are capped at the same M, otherwise
    # the comparison measures budget rather than the guide: naive gets max_neg_routes=M and
    # the proposal gets M=L=M.
    ap.add_argument("--m-sweep", default="", dest="m_sweep")
    # Sweep the ENUMERATION budget L while the admission cap M stays fixed. 43% of what the
    # query pool returns is already in the master (memory: baseline-mechanisms), and the
    # call is capped at M, so asking for more columns and keeping only the NEW ones can
    # refill a stale pool without another pricing call. L > M costs something: RouteOpt
    # tightens its rc_std only after `cap` routes are collected, so a larger cap prunes later.
    ap.add_argument("--l-sweep", default="", dest="l_sweep")
    # Sweep the STALL response: after a query that adds nothing new, move the step instead of
    # repeating the identical price next iteration (ppp/strategy.py stall_mode).
    #   off | downK | upK   e.g. "off,down4,up2"
    ap.add_argument("--stall-sweep", default="", dest="stall_sweep")
    # Rungs of the pricer ladder: hybrid/astar (+ --astar-dominance) are ELEMENTARY,
    # routeopt_* are ng. Never compare an iteration count across that boundary -- the two
    # masters converge to different LP values.
    ap.add_argument("--pricer", default="hybrid",
                    choices=["hybrid", "julia", "astar",
                             "routeopt_exact", "routeopt_heavy", "routeopt_light"])
    ap.add_argument("--astar-dominance", type=int, default=0, choices=[0, 1, 2],
                    dest="astar_dominance")
    # 0 = RouteOpt's CVRP default (8, and it never grows). LP values are NOT comparable
    # across ng: a larger ng is a tighter relaxation and converges to a higher bound.
    ap.add_argument("--ng-size", type=int, default=0, dest="ng_size")
    ap.add_argument("--no-ip", action="store_true", dest="no_ip",
                    help="skip the final integer master -- it is a downstream step, it "
                         "dominated wall clock in the pricer sweeps, and its cost depends "
                         "on the POOL rather than on the pricer being compared")
    ap.add_argument("--iter-trace", action="store_true", dest="iter_trace",
                    help="store the per-iteration trace (ppp/itertrace.py) in every record: "
                         "RMP s, pricing s and calls at lambda / at the query, new columns "
                         "from each, QP / GNN / baseline-model s, race saving; implies the "
                         "--time-breakdown timers")
    ap.add_argument("--no-naive", action="store_true", dest="no_naive",
                    help="omit the naive arm (report it separately as non-converging)")
    ap.add_argument("--out", default="artifacts/results/ppp/xml_eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--pricing-time-limit", type=float, default=30.0)
    ap.add_argument("--cg-time-limit", type=float, default=0.0, dest="cg_time_limit",
                    help="per-arm CG wall cap in s (0 = none), on the reported clock "
                         "(cg_secs_par); a capped arm is recorded with status time_limit")
    ap.add_argument("--max-expansions", type=int, default=300_000)
    ap.add_argument("--time-breakdown", action="store_true", dest="time_breakdown",
                    help="record per-component times (RMP, pricing at the anchor and at "
                         "the query price, min-norm QP, network; ppp/timing.py) and warm "
                         "every arm up on the first instance so no arm pays JIT/first-call "
                         "costs")
    # adm(lambda) feedback on the guide's step: hold the share of returned columns that are
    # still admissible at lambda near this target instead of using a fixed alpha. 0 = off.
    ap.add_argument("--alpha-ctrl", type=float, default=0.0, dest="alpha_ctrl")
    ap.add_argument("--ctrl-gain", type=float, default=0.25, dest="ctrl_gain")
    ap.add_argument("--ctrl-hi", type=float, default=4.0, dest="ctrl_hi",
                    help="upper clamp on the controlled step; 2/10 instances sat at the 4.0 "
                         "default for 13-40% of their calls, so it binds")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--phase", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level="WARNING", format="%(asctime)s %(levelname)s %(message)s")
    shard_dir = os.path.join(args.out, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.instances, "*.vrp")))
    if args.limit:
        files = files[:args.limit]
    if args.nproc > 1:
        files = [f for k, f in enumerate(files) if k % args.nproc == args.phase]
    todo = [f for f in files
            if not os.path.exists(os.path.join(shard_dir, os.path.basename(f)[:-4] + ".json"))]
    arms = build_arms(args)
    print(f"arms: {list(arms)}   remaining: {len(todo)}/{len(files)}", flush=True)
    if not todo:
        return
    # RouteOpt pricers (R3/R4) never touch Julia: only the A*/labeling pricers need it
    jl = None if args.pricer.startswith("routeopt") else boot_julia(LOG)
    strat = {}
    for name, v in arms.items():
        if isinstance(v, tuple) and v[0] not in ("NAIVE_M", "BASELINE") and len(v) != 4:
            path, raw = v[0].removesuffix("@raw"), v[0].endswith("@raw")
            strat[name] = PredictorStrategy(path, scale=v[1],
                                            canon_dual=False if raw else None)
        elif isinstance(v, tuple) and len(v) == 4:
            # NAME=PATH@raw deploys the checkpoint at the solver's raw dual (no min-norm
            # QP) whatever it was trained on; a checkpoint trained with --anchor raw does
            # that without the suffix.
            path, raw = v[0].removesuffix("@raw"), v[0].endswith("@raw")
            strat[name] = PredictorStrategy(path, scale=v[1],
                                            canon_dual=False if raw else None)
    kw_base = dict(pricer=args.pricer, seed_savings=True, max_iter=args.max_iter,
              schedule=args.schedule, max_neg_routes=args.M,
              pricing_time_limit=args.pricing_time_limit,
              astar_max_expansions=args.max_expansions,
              astar_dominance=args.astar_dominance, ng_size=args.ng_size,
              solve_ip=not args.no_ip, cg_time_limit=args.cg_time_limit, logger=LOG)
    from ppp.timing import CGTimer

    def run_arm(inst, name, v):
        timer = CGTimer() if (args.time_breakdown or args.iter_trace) else None
        box = {}

        def on_solver(cg):
            timer.attach(cg)
            if args.iter_trace:
                cg.enable_trace()
            box["cg"] = cg
        kw = dict(kw_base, on_solver=on_solver) if timer else kw_base
        t0 = time.time()
        stab = None
        if isinstance(v, tuple) and v[0] == "BASELINE":
            prop, stab = make_baseline(v[1], v[2], args.M, args.accept, args.max_expansions)
            res, calls = run_ppp(inst, jl, proposal=prop, stabilizer=stab, **kw)
            _ds = getattr(prop, "dual_strategy", None)
            online = dict(_ds.stats) if isinstance(getattr(_ds, "stats", None), dict) else None
        elif isinstance(v, tuple) and v[0] == "NAIVE_M":
            res, calls = run_ppp(inst, jl, **{**kw, "max_neg_routes": v[1]})
        elif isinstance(v, tuple) and len(v) == 4 and v[2] == "STALL":
            tag = v[3]
            if tag == "off":
                mode, kmax, sig = "off", 4, 0.0
            elif tag.startswith("down"):
                mode, kmax, sig = "down", int(tag[4:] or 4), 0.0
            elif tag.startswith("up"):
                mode, kmax, sig = "up", int(tag[2:] or 4), 0.0
            else:                                 # jitNNN: jitter with sigma = NNN
                mode, kmax, sig = "jitter", 4, float(tag[3:])
            prop = PerturbedProposal(dual_strategy=strat[name], mode="kbest",
                                     accept=args.accept, tau=0.0, M=args.M, L=args.M, J=1,
                                     max_expansions=args.max_expansions,
                                     stall_mode=mode, stall_max=kmax, stall_sigma=sig)
            res, calls = run_ppp(inst, jl, proposal=prop, **kw)
        elif isinstance(v, tuple) and len(v) == 4 and v[2] == "L":
            # L > M: enumerate more, admit at most M new columns (see --l-sweep)
            prop = PerturbedProposal(dual_strategy=strat[name], mode="kbest",
                                     accept=args.accept, tau=0.0, M=args.M, L=v[3],
                                     J=1, max_expansions=args.max_expansions)
            res, calls = run_ppp(inst, jl, proposal=prop, **kw)
        elif isinstance(v, tuple) and len(v) == 3:
            m = v[2]
            prop = PerturbedProposal(dual_strategy=strat[name], mode="kbest",
                                     accept=args.accept, tau=0.0, M=m, L=max(m, 10),
                                     J=1, max_expansions=args.max_expansions)
            res, calls = run_ppp(inst, jl, proposal=prop, **{**kw, "max_neg_routes": m})
        elif v is None:
            res, calls = run_ppp(inst, jl, **kw)
        elif v == "OLD":
            old = dict(kw); old.update(pricer="julia", seed_savings=False)
            res, calls = run_ppp(inst, jl, **old)
        elif args.deploy == "proposal":
            # Algorithm 1: generate at y~, admit on rc(lambda)<0, top-M.
            prop = PerturbedProposal(dual_strategy=strat[name], mode="kbest",
                                     accept=args.accept, tau=0.0, M=args.M, L=args.M,
                                     J=1, max_expansions=args.max_expansions,
                                     alpha_ctrl=args.alpha_ctrl, ctrl_gain=args.ctrl_gain,
                                     ctrl_hi=args.ctrl_hi)
            res, calls = run_ppp(inst, jl, proposal=prop, **kw)
        else:
            res, calls = run_ppp(inst, jl, dual_strategy=strat[name],
                                 guide_lambda_test=(args.deploy == "gated"), **kw)
        rec = {
            "iters": res.iterations, "cols": len(res.routes), "espprc": calls,
            "lp": res.lp_bound, "cert": bool(res.lp_certified), "status": res.status,
            # `secs` is the whole call. `cg_secs` is column generation ALONE and is the
            # only one comparable across pricers: `ip_secs` is a downstream integer
            # master over whatever pool CG produced, and an undominated LIGHT pool makes
            # a far harder MIP (X-n162-k11: 139 s under EXACT, ~6150 s under LIGHT).
            "secs": time.time() - t0,
            "cg_secs": float(getattr(res, "cg_secs", 0.0)),
            # race4: the two-server wall clock on this trajectory (== cg_secs for any
            # schedule that does not race); race_saved/n_race make it auditable
            "cg_secs_par": float(getattr(res, "cg_secs_par", 0.0)),
            "race_saved": float(getattr(res, "race_saved", 0.0)),
            "n_race": int(getattr(res, "n_race", 0)),
            # LIGHT phase (before the first EXACT call) vs the sticky EXACT tail
            "n_misprice": int(getattr(res, "n_misprice", 0)),
            "alpha_trace": ([round(float(x), 4) for x in prop.alpha_trace]
                            if args.alpha_ctrl > 0 and "prop" in dir() and prop is not None
                            and getattr(prop, "alpha_trace", None) else []),
            "it_light": int(getattr(res, "it_light", -1)),
            "t_light": float(getattr(res, "t_light", -1.0)),
            "ip_secs": float(getattr(res, "ip_secs", 0.0))}
        if isinstance(v, tuple) and v[0] == "BASELINE" and online is not None:
            rec["online"] = online
        if timer:
            rec.update(timer.record())
        if args.iter_trace and box.get("cg") is not None and box["cg"].trace is not None:
            rec["trace"] = box["cg"].trace.export()
        if stab is not None:
            rec["stab"] = {k: (float(x) if isinstance(x, (int, float, np.floating, np.integer))
                               else x) for k, x in stab.stats.items()}
            rec["n_mispricing"] = int(stab.stats.get("n_mispricing", 0))
        return rec

    if args.time_breakdown:
        # warm-up: Julia compiles the enumerator and torch builds its kernels on first use;
        # without this the first arm on the first instance of every shard pays for both
        warm = read_instance(todo[0])
        for name, v in arms.items():
            run_arm(warm, name, v)
    for f in todo:
        inst = read_instance(f)
        row = {"instance": inst.name, "n": int(inst.num_customers), "methods": {}}
        for name, v in arms.items():
            row["methods"][name] = run_arm(inst, name, v)
        json.dump(row, open(os.path.join(shard_dir, os.path.basename(f)[:-4] + ".json"), "w"))
        base = row["methods"][list(arms)[0]]
        print(f"  {inst.name}: " + "  ".join(
            f"{m}={row['methods'][m]['iters']}" for m in arms) +
            f"   lp_ok={all(abs(row['methods'][m]['lp']-base['lp'])<1e-6 for m in arms)}",
            flush=True)


if __name__ == "__main__":
    main()
