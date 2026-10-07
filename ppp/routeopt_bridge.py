"""RouteOpt's pricer as a Python-callable oracle -- rungs R3/R4 of the pricer ladder.

The ladder compares pricers, so every rung has to share ONE master; otherwise an iteration
count at one rung means something different from an iteration count at the next. R1/R2 are
the Julia A* enumerator; this module supplies R3/R4 by driving RouteOpt's own labeling
through a line protocol (`src/main/src/pricing_server.cpp`, enabled by NCP_PRICING_SERVER).

WHAT THESE RUNGS ACTUALLY ARE
    RouteOpt is ng-route at ALL THREE pricing levels -- ng memory lives on every label and
    propagates identically. The levels differ only in the dominance predicate and the route
    cap (dominance.hpp:28-48):
        light  no dominance,                       cap  30   -- no certificate
        heavy  rc + resource,                      cap  30   -- no certificate
        exact  rc + resource + ng-subset + rank-1, cap 100+  -- certifies THE ng FAMILY
    So `completed` from level="exact" says no negative ng-route exists; it does NOT say no
    negative ELEMENTARY route exists. An ng master converges to a weaker LP bound than an
    elementary one, so R3/R4 iteration counts are never comparable with R1/R2's -- compare
    naive against perturb WITHIN a rung, never across the elementary/ng boundary.

The protocol channel is a dedicated fd pair, because Gurobi logs through C stdio and
RouteOpt through std::cout; both would otherwise land in the middle of a reply.
"""

import hashlib
import json
import os
import subprocess
import tempfile
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .enumerate import arc_id_table, n_arcs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "solver/RouteOpt/packages/application/cvrp/bin/cvrp")
DEFAULT_CWD = os.path.join(REPO, "solver/RouteOpt/packages/application/cvrp")

LEVELS = ("light", "heavy", "exact")


def write_vrp(path: str, coords, demand, capacity, name: str = "bridge") -> str:
    """Serialize an instance in the TSPLIB form RouteOpt's reader expects."""
    xy = np.asarray(coords, dtype=float)
    dem = np.asarray(demand, dtype=float)
    n = xy.shape[0]
    with open(path, "w") as f:
        f.write(f"NAME : {name}\nCOMMENT : ncp-bridge\nTYPE : CVRP\n")
        f.write(f"DIMENSION : {n}\nEDGE_WEIGHT_TYPE : EUC_2D\n")
        f.write(f"CAPACITY : {int(round(float(capacity)))}\n")
        f.write("NODE_COORD_SECTION\n")
        for i in range(n):
            f.write(f"{i + 1} {xy[i, 0]:.10g} {xy[i, 1]:.10g}\n")
        f.write("DEMAND_SECTION\n")
        for i in range(n):
            f.write(f"{i + 1} {int(round(float(dem[i])))}\n")
        f.write("DEPOT_SECTION\n1\n-1\nEOF\n")
    return path


class RouteOptServer:
    """One `cvrp` subprocess pinned to one instance, answering price-at-a-dual requests."""

    def __init__(self, vrp_path: str, binary: Optional[str] = None,
                 cwd: Optional[str] = None, env_extra: Optional[dict] = None,
                 ub: float = 1e9, light_col_ub: Optional[int] = None,
                 ng_size: Optional[int] = None):
        # The server runs with cwd = the cvrp package dir (so its `model/` resolves), so a
        # relative instance path would be looked up in the wrong place and RouteOpt would
        # exit before the handshake.
        self.vrp_path = os.path.abspath(vrp_path)
        vrp_path = self.vrp_path
        if not os.path.exists(vrp_path):
            raise FileNotFoundError(f"instance not found: {vrp_path}")
        binary = binary or os.environ.get("NCP_ROUTEOPT_BIN", DEFAULT_BIN)
        # The server resolves `model/` and its xgboost artifacts RELATIVE TO ITS CWD, so a
        # caller who repoints the binary (a released copy of this code, with no vendored
        # solver/ tree under REPO) needs the matching cwd as well. The binary always sits at
        # <app>/bin/cvrp, so derive <app> from it; NCP_ROUTEOPT_CWD overrides. With neither
        # env var set this is exactly DEFAULT_CWD as before.
        cwd = cwd or os.environ.get("NCP_ROUTEOPT_CWD") or (
            DEFAULT_CWD if os.path.abspath(binary) == os.path.abspath(DEFAULT_BIN)
            else os.path.dirname(os.path.dirname(os.path.abspath(binary))))
        if not os.path.exists(binary):
            raise FileNotFoundError(f"RouteOpt binary not found: {binary}")

        # Dedicated protocol fds: reply_r/reply_w carry C++ -> Python, req_r/req_w the
        # other way, leaving stdout/stderr free for solver chatter.
        req_r, req_w = os.pipe()
        rep_r, rep_w = os.pipe()
        os.set_inheritable(req_r, True)
        os.set_inheritable(rep_w, True)

        env = dict(os.environ)
        env["NCP_PRICING_SERVER"] = "1"
        env["NCP_SERVER_IN_FD"] = str(req_r)
        env["NCP_SERVER_OUT_FD"] = str(rep_w)
        env.setdefault("OMP_NUM_THREADS", "1")
        # RouteOpt preallocates ~1.5 GB of label arena, sized for a long branch-and-bound
        # run. A pricing server answers one small instance, and training walks hundreds of
        # them, so at full size only a handful of servers fit and every instance switch
        # pays a fresh spawn. At 0.05 a server is 110 MB and spawns in 0.10 s instead of
        # 1.5 GB / 1.6 s, and both arenas still grow on demand. VERIFIED bit-identical:
        # same routes, same reduced costs, same `completed`, over 7 duals x 2 levels at
        # n=35 and n=100. Do not go much lower -- 0.01 thrashes the growth path (3.3 ms
        # per call at n=35 against 0.44).
        env.setdefault("NCP_PRICING_MEM_SCALE", "0.05")
        # LIGHT and HEAVY set their own route cap (30) and ignore the per-request one, so
        # without this a LIGHT rung would price 30 columns while every other rung prices
        # L. The column budget is not a detail here -- raising RouteOpt's LIGHT cap alone,
        # with no learning at all, is worth -38.9% iterations -- so the ladder holds it
        # fixed and lets the LABELING be the only thing that differs. RouteOpt's stock 30
        # is a separate, already-measured effect, not part of this comparison.
        if light_col_ub:
            env["NCP_LIGHT_COL_UB"] = str(int(light_col_ub))
        # ng memory size. RouteOpt's CVRP default is 8 and never grows (its augmentation is
        # VRPTW-only), which at n=100 makes the ng family loose enough that the perturbed
        # argmin is a non-elementary route almost every time.
        if ng_size:
            env["NCP_NG_SIZE"] = str(int(ng_size))
        env.setdefault("GRB_LICENSE_FILE", "/home/xinyuan/gurobi.lic")
        gh = env.get("GUROBI_HOME", "/home/xinyuan/softwares/gurobi1202/linux64")
        env["GUROBI_HOME"] = gh
        env["LD_LIBRARY_PATH"] = ":".join(x for x in [
            os.path.join(gh, "lib"),
            os.path.join(REPO, "solver/RouteOpt/packages/external/xgb/lib"),
            env.get("LD_LIBRARY_PATH", ""),
        ] if x)
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})

        self.proc = subprocess.Popen(
            [binary, vrp_path, "-u", str(ub)],
            cwd=cwd, env=env, pass_fds=(req_r, rep_w),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL if os.environ.get("NCP_BRIDGE_QUIET", "1") != "0"
            else None,
        )
        os.close(req_r)
        os.close(rep_w)
        self._w = os.fdopen(req_w, "w")
        self._r = os.fdopen(rep_r, "r")

        self.info = self._read()
        if not self.info.get("ready"):
            raise RuntimeError(f"pricing server handshake failed: {self.info}")
        self.dim = int(self.info["dim"])
        self.num_row = int(self.info["num_row"])
        self.n = self.dim - 1

    # -- protocol ----------------------------------------------------------

    def _read(self) -> dict:
        while True:
            line = self._r.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"pricing server closed the channel (exit={rc}). "
                                   "Re-run with NCP_BRIDGE_QUIET=0 to see its stderr.")
            line = line.strip()
            if line.startswith("@@NCP@@ "):
                line = line[len("@@NCP@@ "):]
            if not line.startswith("{"):
                continue          # stray solver output on a shared channel
            return json.loads(line)

    def _send(self, obj: dict) -> dict:
        self._w.write(json.dumps(obj) + "\n")
        self._w.flush()
        return self._read()

    # -- public ------------------------------------------------------------

    def cost_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        r = self._send({"cmd": "costmat"})
        return (np.asarray(r["cost"], dtype=float),
                np.asarray(r["demand"], dtype=float))

    def price(self, pi: Sequence[float], level: str = "exact",
              cap: int = 0, time_limit: float = 0.0,
              rc_std: Optional[float] = None) -> dict:
        """Price at an arbitrary dual.

        `pi` is the CUSTOMER dual vector (length n). It is placed at RouteOpt's customer
        rows and the vehicle-count row is zero-filled, which is what makes this pricer
        answer the same question the Python master asks -- that master has no fleet row.

        Returns 0-based padded paths ([0, c..., n+1]) to match the Julia pricers, their
        reduced costs, their true costs, and `completed` (level="exact" only).
        """
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
        vec = [0.0] * self.num_row
        p = np.asarray(pi, dtype=float)
        vec[:len(p)] = [float(x) for x in p]
        req = {"pi": vec, "level": level}
        if cap:
            req["cap"] = int(cap)
        if time_limit and time_limit > 0:
            req["time_limit"] = float(time_limit)
        if rc_std is not None:
            req["rc_std"] = float(rc_std)
        r = self._send(req)
        if not r.get("ok"):
            raise RuntimeError(f"pricing failed: {r}")
        paths0 = [[0] + [int(v) for v in seq] + [self.n + 1] for seq in r["cols"]]
        return {
            "paths": paths0,
            "rc": np.asarray(r["rc"], dtype=float),
            "cost": np.asarray(r["cost"], dtype=float),
            "completed": bool(r["completed"]),
            "level": r.get("level", level),
            # Labeling telemetry (see cvrp_pricing_controller.hpp). n_label = labels
            # created, n_surv = labels surviving dominance (the frontier), n_domchk =
            # pairwise dominance comparisons. Per call, not cumulative.
            "n_label": int(r.get("n_label", 0)),
            "n_surv": float(r.get("n_surv", 0.0)),
            "n_domchk": float(r.get("n_domchk", 0.0)),
        }

    def close(self):
        try:
            self._w.write(json.dumps({"cmd": "quit"}) + "\n")
            self._w.flush()
        except Exception:
            pass
        for h in (self._w, self._r):
            try:
                h.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # Last-resort reaper: a leaked server holds ~1.5 GB and an idle Gurobi license slot.
        try:
            self.close()
        except Exception:
            pass


class RouteOptPricing:
    """`PricingProblem.solve`-compatible pricer backed by RouteOpt.

    Drop-in for `ppp/cg/solver.py`: same signature, same contract that `completed=True`
    means "no improving column exists" -- for the ng family this pricer searches.

    `exact_dominance` is honoured exactly as `PricingProblem` honours it, and for the same
    reason: the driver's CASE A prices heuristically until nothing is found and only then
    escalates, so a heuristic level must be paired with an exact certificate or the run
    stops at whatever LP value the heuristic happened to stall at -- and two arms that stop
    at DIFFERENT LP values have incomparable iteration counts. With `level="light"` this
    reproduces RouteOpt's own LIGHT -> EXACT escalation; with `level="exact"` both calls are
    exact and the flag is a no-op.
    """

    def __init__(self, n: int, coords, demand, capacity, level: str = "exact",
                 max_neg_routes: int = 50, time_limit: float = 0.0,
                 workdir: Optional[str] = None, verify_costs=None,
                 exact_level: str = "exact", ng_size: Optional[int] = None):
        self.n = int(n)
        self.ng_size = ng_size
        # Per-call override of RouteOpt's initial rc_std. It starts at RC_TOLERANCE (-1e-5)
        # and only tightens once `num_col_generated_ub` routes have been collected, so the
        # early part of every search prunes almost nothing. Seeding it from the previous
        # call's L-th best reduced cost prunes from the start. NOTE this bounds CONCATENATION
        # only (pricing_functors.hpp:181-214) -- forward label extension is bounded by the
        # bucket bounds, not by rc_std -- so the ceiling on this is however much of an EXACT
        # call is concatenation.
        self.rc_std_override = None
        self.level = level
        self.exact_level = exact_level
        self.max_neg_routes = int(max_neg_routes)
        self.time_limit = float(time_limit)
        self._tmp = None
        if workdir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="ncp_bridge_")
            workdir = self._tmp.name
        path = os.path.join(workdir, "bridge.vrp")
        write_vrp(path, coords, demand, capacity)
        # RouteOpt's own ladder keeps only MaxNumRoutesInLighterHeur = 30 routes per LIGHT
        # call and allows up to MaxNumRoutesInExactPricingHigh = 1000 per EXACT call. We
        # normally tie the LIGHT keep-cap to max_neg_routes so one knob caps everything;
        # NCP_PRICER_LIGHT_UB decouples them, which is what reproducing the stock
        # configuration (LIGHT 30 -> EXACT 1000) needs. Unset = previous behaviour.
        _lub = os.environ.get("NCP_PRICER_LIGHT_UB")
        self.srv = RouteOptServer(path,
                                  light_col_ub=int(_lub) if _lub else self.max_neg_routes,
                                  ng_size=ng_size)
        self.n_exact = 0
        self.n_heur = 0
        self.last = {}
        self._coords, self._demand, self._capacity = coords, demand, capacity
        if verify_costs is not None:
            self.verify(verify_costs)

    def as_pool(self, level: Optional[str] = None) -> "RouteOptPool":
        """A pool view sharing THIS pricer's server -- one process, no extra 1.5 GB."""
        return RouteOptPool(self._coords, self._demand, self._capacity,
                            level=level or self.level,
                            max_neg_routes=self.max_neg_routes,
                            time_limit=self.time_limit, server=self.srv,
                            all_signs=False, ng_size=self.ng_size)

    def verify(self, distance: np.ndarray, tol: float = 0.0):
        """Assert the pricer's arc costs equal the master's.

        RouteOpt rounds EUC_2D as floor(sqrt(float32)+0.5); the Python reader uses
        numpy's rint on a float64 sqrt. They agree on every instance tested, but a
        disagreement would make the pricer optimize a different objective from the master
        while every diagnostic still looked healthy, so it is checked rather than assumed.
        """
        cm, _dem = self.srv.cost_matrix()
        ref = np.asarray(distance, dtype=float)[:self.n + 1, :self.n + 1]
        d = np.abs(cm - ref).max()
        if d > tol:
            bad = int((np.abs(cm - ref) > tol).sum())
            raise AssertionError(
                f"RouteOpt/master distance mismatch: max|d|={d}, {bad} entries differ. "
                "The pricer would be optimizing a different objective from the master.")
        return d

    def solve(self, pi, exact_dominance: bool, existing) -> Tuple[List[List[int]], List[float], bool]:
        level = self.exact_level if exact_dominance else self.level
        r = self.srv.price(pi, level=level, cap=self.max_neg_routes,
                           time_limit=self.time_limit)
        self.last = {"level": r["level"], "n": len(r["paths"]),
                     "completed": r["completed"]}
        if r["completed"]:
            self.n_exact += 1
        else:
            self.n_heur += 1
        rc = r["rc"]
        neg = np.nonzero(rc < -1e-6)[0]
        return ([r["paths"][i] for i in neg], [float(rc[i]) for i in neg],
                bool(r["completed"]))

    @property
    def exact_frac(self):
        t = self.n_exact + self.n_heur
        return self.n_exact / t if t else 0.0

    def close(self):
        self.srv.close()
        if self._tmp is not None:
            self._tmp.cleanup()


# --------------------------------------------------------------------- pooling


class RouteOptPool:
    """Training-side view of the bridge: a pool of routes at an arbitrary price.

    Mirrors `Enumerator.enumerate` / `LightPricer.pool` closely enough for
    `ppp/train.py::state_pool`. Two differences are inherent to the backend and matter
    for what the gradient means:

      * `r_next = inf`. RouteOpt returns routes, not a bound on the ones it did not
        return, so every depth test (Theorem 8's exact-replay condition) degenerates to
        "not certified" -- the same situation as the `julia` backend.
      * the pool holds only NEGATIVE-reduced-cost routes, because that is what
        `new_cols` is. The expectation the gradient estimates is therefore over the
        improving family, not the whole local family.

    Servers are shared through an LRU keyed by instance rather than created per state.
    With the arena scaled down (see `RouteOptServer`) one holds ~110 MB and spawns in
    0.10 s, so the default cache of 24 covers a wide walk; training additionally visits
    states grouped by instance, which makes misses rare either way.
    """

    _cache: "OrderedDict[str, RouteOptServer]" = OrderedDict()
    _cache_max = int(os.environ.get("NCP_BRIDGE_CACHE", "24"))
    _cache_dir: Optional[tempfile.TemporaryDirectory] = None

    def __init__(self, coords, demand, capacity, level: str = "exact",
                 max_neg_routes: int = 50, time_limit: float = 0.0,
                 server: Optional[RouteOptServer] = None,
                 all_signs: bool = True, ng_size: Optional[int] = None):
        self.ng_size = ng_size
        # Per-call override of RouteOpt's initial rc_std. It starts at RC_TOLERANCE (-1e-5)
        # and only tightens once `num_col_generated_ub` routes have been collected, so the
        # early part of every search prunes almost nothing. Seeding it from the previous
        # call's L-th best reduced cost prunes from the start. NOTE this bounds CONCATENATION
        # only (pricing_functors.hpp:181-214) -- forward label extension is bounded by the
        # bucket bounds, not by rc_std -- so the ceiling on this is however much of an EXACT
        # call is concatenation.
        self.rc_std_override = None
        # all_signs: collect the top-L by reduced cost regardless of SIGN. On by default
        # for a training pool, because the ppp gradient is an expectation over the local
        # column family: with RouteOpt's stock improving-only rule the pool empties exactly
        # as the LP nears optimality, and those states contribute a zero gradient rather
        # than a small one. Deployment (RouteOptPricing) leaves it off -- there the pool
        # IS the set of columns to add, and a non-improving column is not one.
        self.all_signs = bool(all_signs)
        self._injected = server        # share one process with a RouteOptPricing
        xy = np.asarray(coords, dtype=float)
        dem = np.asarray(demand, dtype=float)
        if dem.shape[0] == xy.shape[0] - 1:          # harvested states omit the depot
            dem = np.concatenate([[0.0], dem])
        self.n = xy.shape[0] - 1
        self.level = level
        self.max_neg_routes = int(max_neg_routes)
        self.time_limit = float(time_limit)
        self.arc_tab = arc_id_table(self.n)
        self.d_arcs = n_arcs(self.n)
        # ng_size and the route cap go INTO the cache key: two pools that differ in either
        # must not share a server, since both are process-level env settings read once.
        self.key = hashlib.sha1(
            np.ascontiguousarray(xy).tobytes() + np.ascontiguousarray(dem).tobytes()
            + repr((float(capacity), ng_size, int(max_neg_routes))).encode()).hexdigest()
        self._coords, self._demand, self._capacity = xy, dem, float(capacity)

    @classmethod
    def _dir(cls) -> str:
        if cls._cache_dir is None:
            cls._cache_dir = tempfile.TemporaryDirectory(prefix="ncp_bridge_pool_")
        return cls._cache_dir.name

    def _server(self) -> RouteOptServer:
        if self._injected is not None:
            return self._injected
        c = RouteOptPool._cache
        if self.key in c:
            c.move_to_end(self.key)
            return c[self.key]
        path = os.path.join(self._dir(), f"{self.key}.vrp")
        if not os.path.exists(path):
            write_vrp(path, self._coords, self._demand, self._capacity, name=self.key[:8])
        _lub = os.environ.get("NCP_PRICER_LIGHT_UB")
        srv = RouteOptServer(path,
                             light_col_ub=int(_lub) if _lub else self.max_neg_routes,
                             ng_size=self.ng_size)
        c[self.key] = srv
        while len(c) > RouteOptPool._cache_max:
            _k, old = c.popitem(last=False)
            old.close()
        return srv

    def pool(self, y, L: Optional[int] = None):
        """Routes at price `y`: (paths0, rc, completed)."""
        rs = 1e30 if self.all_signs else self.rc_std_override
        r = self._server().price(y, level=self.level,
                                 cap=int(L or self.max_neg_routes),
                                 time_limit=self.time_limit, rc_std=rs)
        return r["paths"], r["rc"], r["completed"]

    def enumerate(self, y, L: int = 100, max_expansions: int = 0, dedup: int = 2,
                  time_limit: float = 0.0, dominance: int = 0):
        """`Enumerator.enumerate`-shaped, so `PerturbedProposal` can be bound to this.

        That binding is what keeps a ladder rung self-consistent: the proposal must
        GENERATE from the same pricer that later CERTIFIES, or the arm is measuring an
        elementary generator against an ng certificate and the two families disagree
        about what an improving column even is.

        `max_expansions`/`dedup`/`dominance` have no analogue here and are ignored;
        `r_next = inf` and `certified = False` because RouteOpt reports routes, not a
        bound on the routes it withheld.
        """
        paths, rc, completed = self.pool(y, L=L)
        return {"paths": paths, "rc": np.asarray(rc, dtype=float),
                "delta_L": float("inf"), "r_next": float("inf"),
                "n_expanded": 0, "n_emitted": len(paths), "n_pruned": 0,
                "completed": bool(completed), "certified": False}

    @classmethod
    def shutdown(cls):
        while cls._cache:
            _k, srv = cls._cache.popitem()
            srv.close()
        if cls._cache_dir is not None:
            cls._cache_dir.cleanup()
            cls._cache_dir = None
