"""Our learned query price used as the du Merle CENTER instead of as the pricing dual.

B2's structure with our predictor in place of Kraul's regression: the master is penalized
around a center, and the price the pricer sees is the penalized master's own optimal dual.
Two consequences, both measured on B2 and both absent from our own deployment:
  * a column with rc(pi_sep) < 0 is improving for the master being solved, so there is no
    admission test and NO FALLBACK call (B2 runs at 1.00 pricing calls per iteration);
  * a column already in the master cannot come back (complementary slackness), so the
    duplicate/stale-pool failure mode is impossible rather than merely rare.
Unlike Kraul's instance-level MLP, our predictor is state-conditioned, so the center can be
recomputed every iteration (`recenter=True`) rather than frozen at the first one.
"""
import time

import numpy as np


class GuideCenter:
    # ppp/timing.py wraps PredictorStrategy globally, so this center's QP and network time
    # are already counted; BoxPenaltyLoop must not charge them again as model time.
    self_timed = True

    def __init__(self, path, scale: float = 1.0, canon=None):
        from ppp.model import PredictorStrategy
        self.strat = PredictorStrategy(path, scale=scale, canon_dual=canon)

    def __call__(self, cg):
        pi = np.asarray(cg.master.get_duals(), dtype=float)
        st = cg._build_state(0, pi, cg.master.phase_one_done)
        if not np.any(np.asarray(st.pool_y) > 1e-9):     # no active column: nothing to encode
            return pi
        q = self.strat(pi, st)
        return pi if q is None else np.asarray(q, dtype=float)


class BoxDiagnostics:
    """Per-iteration health of the penalized-master scheme (see the five checks in the
    design discussion). Called before the columns are absorbed.

    box_use   sum(u+v) / (n*eps): how much of the box budget the dual actually spends; 0
              means the penalty never binds and the arm is silently plain CG
    pi_vs_lam ||pi - lambda|| / ||lambda||, lambda = the UNPENALIZED dual over the same pool
              (solved in a throwaway model, so the run is not perturbed)
    pi_vs_q   ||pi - center|| / ||center||: how much of our prediction the columns clip away
    mispriced fraction of the returned columns with rc(lambda) >= 0 -- improving for the
              penalized master but not for the true RMP
    """

    def __init__(self, every: int = 1, plain_every: int = 0):
        # every: log one iteration in `every`; plain_every: how often to pay the extra
        # UNPENALIZED solve (0 = never; it is O(pool) and the X-set pool reaches 10-30k
        # columns, so it is sampled rather than run every iteration)
        self.rows, self.every, self.plain_every = [], int(every), int(plain_every)
        self.n_seen = 0

    @staticmethod
    def _plain_dual(cg):
        import gurobipy as gp
        from gurobipy import GRB
        n = cg.n
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.Method = 1
        m.Params.Threads = 1
        rows = [m.addConstr(gp.LinExpr() >= 1.0) for _ in range(n)]
        for r in cg.master.routes:
            inc = r.visit_vector(n)
            nz = [i for i in range(n) if inc[i]]
            m.addVar(lb=0.0, obj=r.cost,
                     column=gp.Column([float(inc[i]) for i in nz], [rows[i] for i in nz]))
        m.optimize()
        d = (np.array([max(c.Pi, 0.0) for c in rows]) if m.Status == GRB.OPTIMAL
             else np.zeros(n))
        m.dispose()
        return d

    def __call__(self, loop, cg, pi, center, cols, rcs, eps):
        self.n_seen += 1
        if self.every > 1 and (self.n_seen % self.every):
            return
        mm = cg.master
        u = np.asarray(mm.model.getAttr("X", mm.box_u)) if mm.box_u else np.zeros(cg.n)
        v = np.asarray(mm.model.getAttr("X", mm.box_v)) if mm.box_v else np.zeros(cg.n)
        want_plain = self.plain_every and (self.n_seen % self.plain_every == 0)
        lam = self._plain_dual(cg) if want_plain else None
        pi = np.asarray(pi, dtype=float)
        row = {"it": loop.it, "eps": float(eps),
               "box_use": float((u + v).sum() / max(cg.n * eps, 1e-12)),
               "rows_at_bound": float(np.mean(np.maximum(u, v) > 0.999 * eps)),
               "n_cols": int(len(cols))}
        if lam is not None:
            row["pi_vs_lam"] = float(np.linalg.norm(pi - lam) / max(np.linalg.norm(lam), 1e-12))
        if center is not None:
            c = np.asarray(center, dtype=float)
            row["pi_vs_q"] = float(np.linalg.norm(pi - c) / max(np.linalg.norm(c), 1e-12))
            if lam is not None:
                row["q_vs_lam"] = float(np.linalg.norm(c - lam) / max(np.linalg.norm(lam), 1e-12))
        if len(cols):
            if lam is not None:
                inc = cg.stab_inc(cols)
                rc_lam = np.asarray(rcs, dtype=float) + inc @ (pi - lam)
                row["mispriced"] = float(np.mean(rc_lam >= -1e-6))
            row["new"] = float(np.mean([not cg.stab_known(c0) for c0 in cols]))
        self.rows.append(row)
        # running means into the loop's stats, which the eval script writes to the shard
        for k in ("box_use", "rows_at_bound", "pi_vs_q", "pi_vs_lam", "mispriced", "new"):
            v = [r[k] for r in self.rows if k in r]
            if v:
                loop.stats["diag_" + k] = float(np.mean(v))
        loop.stats["diag_n"] = len(self.rows)
        # the per-sample rows, not just their means: setting a control TARGET for adm(lambda)
        # needs its distribution on this arm, and the centre arm prices at the PENALIZED dual,
        # so its adm is not on the same scale as the query arm's.
        loop.stats["diag_rows"] = self.rows


class CentreAlphaController:
    """adm(lambda) feedback on the CENTRE's step, as a `diag_fn` of BoxPenaltyLoop.

    The query arm gets `adm = share of returned columns with rc(lambda) < 0` for free, and
    holding it at ~0.85 there beats the best fixed alpha by 14% without being told what that
    is ([[adm-lambda-alpha-controller]]). Here the pricer sees the PENALIZED master's dual, so
    rc(lambda) needs the unpenalized dual, which is a fresh LP over the whole pool -- hence
    `every`, which samples it. The same signal and the same target are used deliberately: a
    cheaper proxy would confound "the signal does not transfer" with "the proxy is wrong".

    The loop calls this after each penalized pricing call with everything needed, so no change
    to BoxPenaltyLoop is required. It mutates the centre's own `scale`, which is what alpha is.
    """

    def __init__(self, centre, target: float = 0.85, gain: float = 0.25, every: int = 5,
                 lo: float = 0.1, hi: float = 8.0, band: float = 0.05):
        self.centre = centre
        self.target, self.gain, self.every = float(target), float(gain), max(int(every), 1)
        self.lo, self.hi, self.band = float(lo), float(hi), float(band)
        self.n = 0
        self.alpha = float(getattr(centre.strat, "scale", 1.0))
        self.trace = []
        self.secs = 0.0

    def __call__(self, loop, cg, pi, center, cols, rcs, eps):
        self.n += 1
        if self.n % self.every or not len(cols):
            return
        t0 = time.perf_counter()
        lam = BoxDiagnostics._plain_dual(cg)
        inc = cg.stab_inc(cols)
        rc_lam = np.asarray(rcs, dtype=float) + inc @ (np.asarray(pi, dtype=float) - lam)
        dt = time.perf_counter() - t0
        self.secs += dt
        loop.model_secs += dt                      # so the cost is charged, not hidden
        adm = float(np.mean(rc_lam < -1e-6))
        if adm > self.target + self.band:
            self.alpha = min(self.alpha * (1.0 + self.gain), self.hi)
        elif adm < self.target - self.band:
            self.alpha = max(self.alpha * (1.0 - self.gain), self.lo)
        self.centre.strat.scale = self.alpha
        self.trace.append((int(loop.it), round(adm, 3), round(self.alpha, 4)))
        loop.stats["ctrl_alpha_mean"] = float(np.mean([x[2] for x in self.trace]))
        loop.stats["ctrl_alpha_last"] = self.alpha
        loop.stats["ctrl_adm_mean"] = float(np.mean([x[1] for x in self.trace]))
        loop.stats["ctrl_secs"] = self.secs
        loop.stats["ctrl_n"] = len(self.trace)
