"""Stage 2: train the proposal-price predictor (paper Section 8, eq. 18).

Per optimizer step and state:
    1 enumeration at the anchor y^t   (validation only -- gives D_tau(y^t) for the gain)
    1 enumeration at the proposal y~  (this is the pricing call the method is charged for)
    J perturbations resolved by rescoring, at no pricing cost

Usage:
    python-jl scripts/ppp_train.py --out artifacts/checkpoints/ppp_n35.pt
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ncp.model import build_gnn, save_checkpoint, load_model
from ppp.jl import boot_julia
from ppp.enumerate import Enumerator
from ppp.light import LightPricer
from ppp.routeopt_bridge import RouteOptPool
from ppp.dual import fleet_lower_bound
from ppp.model import proposal_dual
from ppp.sampler import Pool, SingleCallSampler
from ppp.train import state_pool, surrogate, objective_gain

LOG = logging.getLogger("ppp.train")


def load_states(path, max_states=0):
    """A single .pt list, a harvest directory of shards, or a COMMA LIST of either.

    A comma list is the DAgger aggregation D_0 u D_1 u ...: `max_states` is then split
    evenly over the sources, so round k trains on an equal mix of the naive-CG trajectory
    and every guided trajectory harvested so far instead of drowning one in the other
    ([[on-policy-pool-is-self-referential]]: union the banks, do not swap).
    """
    if "," in path:
        parts = [q for q in path.split(",") if q]
        per = max(max_states // len(parts), 1) if max_states else 0
        out = []
        for q in parts:
            out.extend(load_states(q, per))
        LOG.info("aggregated %d states from %d sources", len(out), len(parts))
        return out
    states = _load_one(path)
    if max_states and len(states) > max_states:
        step = max(len(states) // max_states, 1)
        states = [states[i] for i in range(0, len(states), step)][:max_states]
    return states


def _load_one(path):
    """A single .pt list, or a harvest directory of per-instance shards."""
    if os.path.isdir(path):
        import glob as _g
        shard_dir = os.path.join(path, "shards")
        shard_dir = shard_dir if os.path.isdir(shard_dir) else path
        out, ncert, tot = [], 0, 0
        for f in sorted(_g.glob(os.path.join(shard_dir, "*.pt"))):
            d = torch.load(f, weights_only=False)
            tot += 1
            ncert += int(bool(d.get("certified", True)))
            out.extend(d["states"] if isinstance(d, dict) and "states" in d else d)
        LOG.info("loaded %d states from %d shards (%d certified)", len(out), tot, ncert)
        return out
    return torch.load(path, weights_only=False)


def make_cfg(args, n):
    return {
        "in_dim": 14, "edge_dim": 2, "hidden": args.hidden, "layers": args.layers,
        "dropout": 0.0, "drop_capacity": False, "cap_feature_idx": [2, 9],
        "backbone": "edgenode", "edge_hidden": 32, "edge_hidden_mult": 3,
        "dataset_cfg": {"k_horizon": 3, "knn": args.knn,
                        "newton": {"tau": 50.0, "gamma": 1.0, "K": 1.0}},
        # "canon": anchor (and network input) = lam0, the MIN-NORM face dual; deploy runs the
        # QP every iteration. "raw": lam0_raw, the solver's own vertex dual; PredictorStrategy
        # follows this key, so a raw checkpoint deploys with NO QP anywhere.
        "route": "ppp", "n": n, "method": "ppp", "master": "covering", "anchor": args.anchor,
        "guide_param": "ppp_raw", "encoder": args.encoder,
        "col_filter": args.col_filter, "lam_rel": args.lam_rel, "tau": args.tau, "J": args.J,
        "L": args.L, "noise": args.noise, "sigma": args.sigma, "K_mode": args.K_mode,
        "pricer": args.pricer, "dominance": args.dominance,
        "astar_dominance": args.astar_dominance,
        "grad_correct": bool(args.grad_correct), "gc_ref_L": args.gc_ref_L,
        "objective": args.objective, "no_replay": bool(args.no_replay),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="artifacts/states/n35_cover/states_train_canon.pt")
    ap.add_argument("--out", default="artifacts/checkpoints/ppp_n35.pt")
    ap.add_argument("--init", default="")
    # One-exact-call control variate (memory: grad-correction-control-variate): audit ONE
    # draw I ~ U{1..J} per state with EXACT pricing at the same query price and use
    # a_mean + F_I - C_I in place of a_mean, which is unbiased for the exact-pricing
    # expectation. Measured (CVRP n=35): LIGHT pool cos to the exact gradient 0.84 -> 0.97;
    # an already-exact pool gets slightly WORSE (variance without bias to remove), so use it
    # for heuristic pools. The exact reference is RouteOpt EXACT at --gc-ref-L columns, i.e.
    # the same ng family (the note's condition: same feasible family as D_tau).
    ap.add_argument("--grad-correct", action="store_true", dest="grad_correct")
    ap.add_argument("--gc-ref-L", type=int, default=400, dest="gc_ref_L")
    ap.add_argument("--anchor", default="canon", choices=["canon", "raw"],
                    help="dual the predictor sees and corrects: the min-norm face dual "
                         "(canon, needs the QP at deploy) or the RMP solver's raw dual")
    ap.add_argument("--lam-rel", type=float, default=0.3, dest="lam_rel")
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--J", type=int, default=64)
    ap.add_argument("--L", type=int, default=200)
    ap.add_argument("--noise", default="uniform")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--K-mode", default="lb", choices=["lb", "one"], dest="K_mode")
    ap.add_argument("--max-expansions", type=int, default=300_000)
    ap.add_argument("--encoder", default="geometric",
                    choices=["geometric", "bipartite"])
    ap.add_argument("--col-filter", default="all", choices=["all", "active"],
                    dest="col_filter")
    ap.add_argument("--pricer", default="astar",
                    choices=["astar", "julia", "light", "replay",
                             "routeopt_exact", "routeopt_heavy", "routeopt_light"],
                    help="column generator used to build the pool DURING TRAINING")
    ap.add_argument("--dominance", default="heuristic", choices=["heuristic", "exact"])
    # Ladder rung for --pricer astar: 0 = certifying enumerator (R1), 1 = state dedup
    # (provably the same answer, ~1.2x faster), 2 = Pareto dominance (R2).
    ap.add_argument("--astar-dominance", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--pricer-time-limit", type=float, default=10.0)
    ap.add_argument("--beam-width", type=int, default=16)
    ap.add_argument("--pool-size", type=int, default=128)
    ap.add_argument("--graph-mode", default="knn", choices=["knn", "dense"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    # ---- SCDP theory ablations (scdp_experiment_plan.md, Section 6). All default off. ----
    # --save-every-epoch: also write <out>_ep{k:03d}.pt after every epoch (ep000 = the
    # initialisation), so the full-family residual can be traced along training.
    ap.add_argument("--save-every-epoch", action="store_true", dest="save_every_epoch")
    # --objective: which loss the network is trained (and early-stopped) on.
    #   full        -D_tau(q) + ||q-y||^2/(2 eta) over the WHOLE family (the method)
    #   restricted  the same loss with the family replaced by the state's own RMP columns
    #               R_t u {empty}; needs states harvested with --save-paths
    #   explicit    l_lin(q) = -grad D_tau(y)'(q-y) + ||q-y||^2/(2 eta): the pool is built
    #               at the ANCHOR, so the response is u_tau(y), not u_tau(q); minimiser
    #               q_exp = y + eta grad D_tau(y)
    ap.add_argument("--objective", default="full", choices=["full", "restricted", "explicit"])
    # --no-replay: every draw is resolved by a genuine perturbed pricing call at the query
    # price (A* on shifted arc costs) instead of rescoring one pool. Elementary pricers only.
    ap.add_argument("--no-replay", action="store_true", dest="no_replay")
    ap.add_argument("--exact-expansions", type=int, default=300_000, dest="exact_expansions")
    # stop after this many hours of training (0 = no limit), for equal-time comparisons
    ap.add_argument("--time-budget", type=float, default=0.0, dest="time_budget")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    jl = (None if args.pricer == "light" or args.pricer.startswith("routeopt")
          else boot_julia(LOG))
    states = load_states(args.states, args.max_states)

    # split BY INSTANCE: states from one CG trajectory are near-duplicates
    rng = np.random.default_rng(args.seed)
    names = sorted({str(s["instance"]) for s in states})
    rng.shuffle(names)
    n_val = max(int(round(args.val_frac * len(names))), 1)
    val_names = set(names[:n_val])
    LOG.info("%d states / %d instances -> %d val instances", len(states), len(names), n_val)

    items = []
    for st in states:
        n = int(st["n"])
        dem = np.asarray(st["demand"], dtype=float)
        K = 1 if args.K_mode == "one" else fleet_lower_bound(dem, st["capacity"])
        if args.pricer == "replay":
            if st.get("A_cand") is None:
                continue
            en, lp = None, None
        elif args.pricer == "light":
            en, lp = None, LightPricer(st["coords"], dem, st["capacity"],
                                       beam_width=args.beam_width, pool_size=args.pool_size,
                                       knn=args.knn, graph_mode=args.graph_mode)
        elif args.pricer.startswith("routeopt"):
            en, lp = None, None
            ro = RouteOptPool(st["coords"], dem, st["capacity"],
                              level=args.pricer.split("_", 1)[1],
                              max_neg_routes=args.L, time_limit=args.pricer_time_limit)
            ro_ref = (RouteOptPool(st["coords"], dem, st["capacity"], level="exact",
                                   max_neg_routes=args.gc_ref_L,
                                   time_limit=args.pricer_time_limit)
                      if args.grad_correct else None)
        else:
            en, lp = Enumerator.from_state(jl, st["coords"], st["demand"], st["capacity"]), None
        if not args.pricer.startswith("routeopt"):
            ro = ro_ref = None
        lam_key = "lam0_raw" if args.anchor == "raw" else "lam0"
        items.append({"state": st, "n": n, "lam_bar": np.asarray(st[lam_key], dtype=float),
                      "en": en, "light": lp, "routeopt": ro, "routeopt_ref": ro_ref,
                      "K": K, "demand": dem,
                      "bank": ((np.asarray(st["A_cand"], dtype=float),
                                np.asarray(st["c_cand"], dtype=float))
                               if args.pricer == "replay" else None),
                      "capacity": float(st["capacity"]),
                      "is_val": str(st["instance"]) in val_names})
    train = [it for it in items if not it["is_val"]]
    val = [it for it in items if it["is_val"]]
    LOG.info("train %d states, val %d states", len(train), len(val))

    if args.init:
        blob = torch.load(args.init, map_location=args.device, weights_only=False)
        icfg = blob["cfg"]
        if icfg.get("encoder", "geometric") == "bipartite":
            from ppp.bipartite import build_bipartite_gnn
            model = build_bipartite_gnn(icfg).to(args.device)
            model.load_state_dict(blob["state_dict"])
        else:
            model, _cfg = load_model(args.init, map_location=args.device)
        LOG.info("warm start from %s (encoder=%s)", args.init,
                 icfg.get("encoder", "geometric"))
    else:
        if args.encoder == "bipartite":
            from ppp.bipartite import build_bipartite_gnn
            model = build_bipartite_gnn(make_cfg(args, 35)).to(args.device)
        else:
            model = build_gnn(make_cfg(args, 35)).to(args.device)
    nparam = sum(p.numel() for p in model.parameters())
    LOG.info("model: %d params", nparam)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    anchor_cache = {}

    def restricted_pool(it, y):
        """The state's OWN RMP columns R_t, priced at y (the restricted-family ablation)."""
        st = it["state"]
        if "paths" not in st:
            raise SystemExit("--objective restricted needs states harvested with --save-paths")
        A = np.asarray(st["A_disc"], dtype=float)
        rc = np.asarray(st["c_disc"], dtype=float) - A @ np.asarray(y, dtype=float)
        order = np.argsort(rc)
        return Pool(it["n"], [st["paths"][i] for i in order], rc[order], float("inf"),
                    it["capacity"], it["demand"], arc_tab=it["en"].arc_tab)

    def exact_winner(en, q, e):
        """Genuine perturbed pricing at (q, e): the master coefficients of the winner."""
        dist = en._perturbed_distance(args.tau, e)
        pg = en._pg(np.asarray(q, dtype=float), distance=dist)
        paths, costs, *_rest = en.jl.enumerate_best(
            pg, L=1, max_expansions=args.exact_expansions, dedup=1, dominance=0,
            time_limit=float("inf"))
        a = np.zeros(en.n)
        if len(paths) and float(costs[0]) < 0.0:
            for v in paths[0]:
                if 2 <= int(v) <= en.n + 1:
                    a[int(v) - 2] += 1.0
        return a

    def run_state(it, smp, want_grad, with_anchor):
        """Return (surrogate_or_None, stats). `with_anchor` adds the D_tau(ybar) call."""
        n, en, K, u_dem = it["n"], it["en"], it["K"], it["demand"]
        lp = it.get("light")
        ro = it.get("routeopt")
        d_arcs = (lp.d_arcs if lp is not None
                  else ro.d_arcs if ro is not None
                  else en.d_arcs if en is not None else 0)
        eps = smp.draw(d_arcs, smp.J)
        ctx = torch.enable_grad() if want_grad else torch.no_grad()
        with ctx:
            yt, lam_t, u, g = proposal_dual(model, it, knn=args.knn, device=args.device,
                                            encoder=args.encoder,
                                            col_filter=args.col_filter)
        y_np = yt.detach().cpu().numpy()
        pool_kw = dict(L=args.L, demand=u_dem, capacity=it["capacity"],
                       max_expansions=args.max_expansions, backend=args.pricer,
                       exact_dominance=(args.dominance == "exact"),
                       time_limit=args.pricer_time_limit, light=lp,
                       bank=it.get("bank"), dominance=args.astar_dominance,
                       routeopt=ro)
        if args.objective == "restricted":
            pool_t = restricted_pool(it, y_np)
        elif args.objective == "explicit":
            # the response at the ANCHOR; the anchor pool does not depend on theta, so it
            # is built once per state
            key = id(it)
            if key not in anchor_cache:
                anchor_cache[key] = state_pool(en, it["lam_bar"], **pool_kw)
            pool_t = anchor_cache[key]
        else:
            pool_t = state_pool(en, y_np, **pool_kw)
        s_t = smp.rescore(pool_t, eps)
        a_hat = np.asarray(s_t["a_mean"], dtype=float)
        if args.no_replay and want_grad:
            a_hat = np.mean([exact_winner(en, y_np, eps[:, j]) for j in range(eps.shape[1])],
                            axis=0)
        gc = None
        if want_grad and args.grad_correct and en is not None and not args.no_replay:
            # the one-exact-call correction (paper Section 4.3) on an elementary pool:
            # C_I = pool winner, F_I = genuine perturbed pricing, same draw
            I = int(smp.rng.integers(eps.shape[1]))
            iC = int(s_t["idx"][I])
            C_I = pool_t.A[iC] if iC >= 0 else np.zeros(n)
            gc = exact_winner(en, y_np, eps[:, I]) - np.asarray(C_I, dtype=float)
            a_hat = a_hat + gc
        ro_ref = it.get("routeopt_ref")
        if want_grad and ro_ref is not None:
            # Control variate: audit one draw I with an EXACT call at the same price, so
            # E_I[a_mean + F_I - C_I] = (1/J) sum_j F_j (the exact-family expectation).
            I = int(smp.rng.integers(eps.shape[1]))
            e_I = eps[:, I:I + 1]
            ref = state_pool(en, y_np, **{**pool_kw, "L": args.gc_ref_L, "routeopt": ro_ref})
            iC, iF = int(smp.rescore(pool_t, e_I)["idx"][0]), int(smp.rescore(ref, e_I)["idx"][0])
            C_I = pool_t.A[iC] if iC >= 0 else np.zeros(n)
            F_I = ref.A[iF] if iF >= 0 else np.zeros(n)
            gc = np.asarray(F_I, dtype=float) - np.asarray(C_I, dtype=float)
            a_hat = a_hat + gc
        coeff = K * a_hat - 1.0
        stats = {"n_pool": len(pool_t), "delta_L": pool_t.delta_L,
                 "exact": float(pool_t.exact_replay(args.tau)),
                 "empty": s_t["empty_frac"], "g_norm": float(np.linalg.norm(g.detach().cpu().numpy())),
                 "gain": float("nan"),
                 "gc_hit": float("nan") if gc is None else float(np.any(np.abs(gc) > 1e-9))}
        if with_anchor:
            gn = g.detach().cpu().numpy()
            # full-family gain at y~ (the method's own validation metric)
            pool_a = state_pool(en, it["lam_bar"], **pool_kw)
            s_a = smp.rescore(pool_a, eps)
            pool_f = pool_t if args.objective == "full" else state_pool(en, y_np, **pool_kw)
            s_f = s_t if args.objective == "full" else smp.rescore(pool_f, eps)
            stats["gain_full"] = objective_gain(pool_a, pool_f, s_a, s_f, gn, args.lam_rel,
                                                K, u, n)
            if args.objective == "full":
                stats["gain"] = stats["gain_full"]
            elif args.objective == "restricted":
                ra = restricted_pool(it, it["lam_bar"])
                stats["gain"] = objective_gain(ra, pool_t, smp.rescore(ra, eps), s_t, gn,
                                               args.lam_rel, K, u, n)
            else:                    # explicit: -(l_lin(y~) - l_lin(y)) / (n u)
                gy = 1.0 - K * np.asarray(s_a["a_mean"], dtype=float)
                stats["gain"] = float(gy @ gn - gn @ gn / (2.0 * args.lam_rel)) / n
        if not want_grad:
            return None, stats
        return surrogate(g, coeff, args.lam_rel), stats

    def epoch_order():
        """Visiting order for one epoch.

        Plain permutation everywhere except the RouteOpt backend, where each live server
        costs ~1.5 GB (RouteOpt preallocates its label arena) so only a handful can be
        cached: a fully shuffled walk would respawn a solver for almost every state. Group
        an instance's states together and shuffle the GROUPS -- states from one CG
        trajectory are near-duplicates anyway, which is exactly why the train/val split is
        already made by instance.
        """
        if not args.pricer.startswith("routeopt"):
            return rng.permutation(len(train))
        groups = {}
        for i, it in enumerate(train):
            groups.setdefault(str(it["state"]["instance"]), []).append(i)
        keys = sorted(groups)
        out = []
        for k in rng.permutation(len(keys)):
            g = groups[keys[k]]
            out.extend(g[j] for j in rng.permutation(len(g)))
        return np.asarray(out, dtype=int)

    hist, best, bad = [], -float("inf"), 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stem = os.path.splitext(args.out)[0]
    if args.save_every_epoch:
        save_checkpoint(f"{stem}_ep000.pt", model, {**make_cfg(args, 35), "epoch": 0})
    t_train0 = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = epoch_order()
        model.train()
        acc, tstats, tsur = 0, [], []
        opt.zero_grad()
        for c, i in enumerate(order, 1):
            smp = SingleCallSampler(tau=args.tau, J=args.J, noise=args.noise,
                                    sigma=args.sigma, rng=np.random.default_rng(
                                        args.seed + 7919 * epoch + int(i)))
            sur, stt = run_state(train[i], smp, want_grad=True, with_anchor=False)
            tstats.append(stt)
            if sur is not None:
                tsur.append(float(sur.detach()))
                (sur / args.batch_size).backward()
                acc += 1
            if acc >= args.batch_size or c == len(order):
                if acc:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                opt.zero_grad()
                acc = 0

        model.eval()
        vstats = []
        for i, it in enumerate(val):
            smp = SingleCallSampler(tau=args.tau, J=args.J, noise=args.noise,
                                    sigma=args.sigma, rng=np.random.default_rng(args.seed + i))
            _s, stt = run_state(it, smp, want_grad=False, with_anchor=True)
            vstats.append(stt)
        m = lambda rs, k: float(np.nanmean([r[k] for r in rs])) if rs else float("nan")
        vg = m(vstats, "gain")
        gs = [s["g_norm"] for s in tstats]
        row = dict(epoch=epoch, val_gain=vg, train_surrogate=float(np.mean(tsur)) if tsur else float("nan"),
                   g_std=float(np.std(gs)), train_pool=m(tstats, "n_pool"),
                   val_pool=m(vstats, "n_pool"), g_norm=m(tstats, "g_norm"),
                   exact=m(tstats, "exact"), empty=m(tstats, "empty"),
                   delta_L=m(tstats, "delta_L"), gc_hit=m(tstats, "gc_hit"),
                   val_gain_full=m(vstats, "gain_full"),
                   secs=time.time() - t0)
        hist.append(row)
        tag = ""
        if vg > best:
            best, bad = vg, 0
            save_checkpoint(args.out, model, {**make_cfg(args, 35), "best_val_gain": best})
            tag = " *"
        else:
            bad += 1
        LOG.info("epoch %3d | val gain %+8.5f | best %+8.5f | train sur %+9.3f | "
                 "pool tr %5.1f | |g| %6.3f+-%.3f | exact %.2f | empty %.2f | "
                 "gc hit %.2f | %4.0fs%s",
                 epoch, vg, best, row["train_surrogate"], row["train_pool"], row["g_norm"],
                 row["g_std"], row["exact"], row["empty"], row["gc_hit"], row["secs"], tag)
        if args.save_every_epoch:
            save_checkpoint(f"{stem}_ep{epoch:03d}.pt", model,
                            {**make_cfg(args, 35), "epoch": epoch, "val_gain": vg})
        with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
            json.dump(hist, f, indent=1)
        if args.time_budget > 0 and time.time() - t_train0 > args.time_budget * 3600:
            LOG.info("time budget %.2f h reached at epoch %d", args.time_budget, epoch)
            break
        if epoch >= args.min_epochs and bad >= args.patience:
            LOG.info("early stop at epoch %d (best val gain %+.5f)", epoch, best)
            break
    LOG.info("DONE. best val gain %+.5f -> %s", best, args.out)


if __name__ == "__main__":
    main()
