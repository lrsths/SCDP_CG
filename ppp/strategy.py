"""Algorithm 1's proposal step, and the price-correction arms that drive it.

The RMP price and the proposal price have separate roles and the code keeps them apart:

  * `y^t` (the RMP dual) certifies. Nothing here changes that, which is why Theorem 13
    gives finite exact termination for ANY predictor, lambda, tau, J or M.
  * `y_tilde` (the proposal price) is only where we look. One enumeration there yields the
    pool; J perturbations are then resolved by rescoring, with no further pricing call.

`PerturbedProposal` is the proposal; the arms differ only in the `dual_strategy` handed
to it:
    None                -> P0, perturb at the raw RMP dual (isolates the perturbation)
    NumericalProx       -> P1, the proximal target solved per state (isolates the target)
    a trained predictor -> the amortized method
"""

from typing import Optional

import numpy as np

from .dual import ProximalObjective, fleet_lower_bound
from .sampler import Pool, SingleCallSampler


class PerturbedProposal:
    """One enumeration at the proposal price, then J perturbed draws by rescoring.

    `accept` selects the admission rule, which is a real fork:
      "all"      -- DEFAULT. Keep every pooled column, rc(lambda) >= 0 included: the pool
                    is paid for, and a column "too early" for this dual can become basic
                    later. Part of the race4 default (ppp/cg/solver.py PROPOSAL_SCHEDULES);
                    termination is unaffected because lambda still certifies.
      "lambda"   -- Algorithm 1 line 8: keep only rc(y^t) < 0. What Theorem 13 rests on.
      "proposal" -- keep by rc(y_tilde) < 0, this project's INVARIANT 5.
    """

    def __init__(self, *, dual_strategy=None, tau: float = 8.0, J: int = 32,
                 L: int = 200, M: int = 50, noise: str = "uniform", sigma: float = 1.0,
                 accept: str = "all", max_expansions: int = 300_000,
                 seed: int = 0, rc_tol: float = -1e-6, mode: str = "perturb",
                 rc_std_gamma: float = 0.0, stall_mode: str = "off",
                 alpha_ctrl: float = 0.0, ctrl_band: float = 0.05,
                 ctrl_gain: float = 0.25, ctrl_lo: float = 0.1, ctrl_hi: float = 4.0,
                 stall_max: int = 4, stall_sigma: float = 0.2):
        assert accept in ("lambda", "proposal", "all")
        assert mode in ("perturb", "kbest", "perturb_topm")
        # "kbest"        -- the paper's own falsification competitor (Section 10):
        #                   deterministic M-best at the same price, no perturbation. On this
        #                   codebase it is a STRONGER baseline than the existing pricer,
        #                   whose dominance drops most of the true top-50.
        # "perturb"      -- Algorithm 1 as written: J draws, ONE argmin each (eq. 14), dedup.
        #                   This is the only mode Lemma 7 / Thm 8 cover, and the only one
        #                   Stage 0 validated against genuine perturbed pricing.
        # "perturb_topm" -- one draw, then the M best by PERTURBED score. Not a perturbed
        #                   pricing sample at all (no theory attached), but it cannot
        #                   collapse: it always returns M distinct columns. A noisy k-best /
        #                   diversity injection, tested because "perturb" fails by collapsing.
        # stall_mode: what to do after a query that added NOTHING NEW. The query price is a
        # contraction of lambda's movement (canon absorbs ~60% of the vertex swing, the
        # network another ~40%), so an iteration that leaves the RMP solution unchanged
        # reproduces the SAME price bit-for-bit and therefore the same pool: 68% of our
        # all-duplicate calls are exact repeats (memory: baseline-mechanisms). Moving the
        # step after a stall is Pessoa's mispricing response in our parametrisation:
        #   "down"  scale <- scale * 2^-k  (toward the anchor, k = consecutive stalls)
        #   "up"    scale <- scale * 2^k   (further out)
        #   "jitter" keep the step, perturb the PRICE: y <- y + sigma*u*Unif[-1,1]^n. This is
        #           our own primitive-perturbation mechanism used at deployment, not a move
        #           back toward lambda (measured: damping alpha refreshes the pool but
        #           destroys the iteration cut, -35% -> -9%).
        # The solver reports the outcome through `on_absorbed`; a productive query resets k.
        assert stall_mode in ("off", "down", "up", "jitter")
        self.stall_mode, self.stall_max, self._stall = stall_mode, int(stall_max), 0
        self.stall_sigma = float(stall_sigma)
        self._base_scale = getattr(dual_strategy, "scale", None)
        # Set while a mispricing sequence is retracting the step toward lambda inside one
        # iteration (ppp/cg/solver.py, schedule "misprice"); it overrides the stall rule,
        # which is a BETWEEN-iteration response to the same symptom.
        self._retract = None
        self.mode = mode
        self.dual_strategy = dual_strategy
        self.tau, self.J, self.L, self.M = float(tau), int(J), int(L), int(M)
        self.noise, self.sigma, self.accept = noise, float(sigma), accept
        self.max_expansions = int(max_expansions)
        self.rc_tol = float(rc_tol)
        self.rng = np.random.default_rng(seed)
        # rc_std_gamma > 0 seeds the pricer's initial rc_std from the PREVIOUS call's L-th
        # best reduced cost, scaled by gamma (< 1 is the conservative direction, since
        # reduced costs are negative and scaling toward zero loosens the bound). The duals
        # move little between consecutive CG iterations, so the previous L-th best predicts
        # this one; if the prediction was too tight the pool comes back short and the bound
        # is dropped for the next call, so the scheme self-corrects rather than silently
        # losing columns.
        self.rc_std_gamma = float(rc_std_gamma)
        self._rc_seed = None
        # adm(lambda) feedback on the step. The per-instance optimal alpha spans 0.7-3 and is
        # not predictable from the step norm, but the share of returned columns that are still
        # admissible at lambda is nearly invariant at the optimum (0.84 +- 0.11, coefficient of
        # variation 0.13 against 0.48 for alpha itself). That share is already computed here
        # (`rc_lam` below), so the controller is free: move alpha multiplicatively to hold
        # adm at `alpha_ctrl`. adm DECREASES in alpha, so adm above target => step further.
        # alpha_ctrl=0 disables it and the trained scale is used as-is.
        self.alpha_ctrl = float(alpha_ctrl)
        self.ctrl_band = float(ctrl_band)
        self.ctrl_gain = float(ctrl_gain)
        self.ctrl_lo, self.ctrl_hi = float(ctrl_lo), float(ctrl_hi)
        self._alpha = self._base_scale          # the controller's current step
        self.alpha_trace = []
        self.en = None
        self.stats = []

    def bind(self, enumerator, demand, capacity):
        self.en = enumerator
        self.demand = np.asarray(demand, dtype=float)
        self.capacity = float(capacity)
        return self

    def on_absorbed(self, n_new: int):
        """Called by the solver with the number of genuinely-new columns this query added."""
        if self.stall_mode == "off":
            return
        self._stall = 0 if n_new > 0 else min(self._stall + 1, self.stall_max)

    def step_scale(self, f: float):
        """Scale the guide's step to `f` x the trained one (Wentges retraction; f=0 would be
        the RMP dual itself, which the solver prices through its own certified path instead).
        Returns the new alpha, or None when the strategy has no step to scale."""
        ds = self.dual_strategy
        if ds is None or self._base_scale is None or not hasattr(ds, "scale"):
            return None
        self._retract = float(f)
        ds.scale = (self._alpha if self._alpha is not None else self._base_scale) * float(f)
        return ds.scale

    def step_reset(self):
        """Undo `step_scale`."""
        self._retract = None
        ds = self.dual_strategy
        if ds is not None and self._base_scale is not None and hasattr(ds, "scale"):
            ds.scale = self._alpha if self._alpha is not None else self._base_scale

    def _apply_stall(self):
        ds = self.dual_strategy
        if self._retract is not None:
            return                      # a retraction in progress owns the step
        if self.stall_mode in ("off", "jitter") or self._base_scale is None or ds is None:
            return
        f = (2.0 ** -self._stall) if self.stall_mode == "down" else (2.0 ** self._stall)
        ds.scale = self._base_scale * f

    def _jitter(self, y):
        """Perturb the query price itself after a barren query (keeps ||y - lambda||)."""
        if self.stall_mode != "jitter" or self._stall <= 0:
            return y
        u = float(np.abs(y).mean()) or 1.0
        return np.maximum(y + self.stall_sigma * u * self.rng.uniform(-1.0, 1.0, size=y.shape),
                          0.0)

    def __call__(self, lam, state):
        """Return (routes0, rc_at_lambda, n_pricing_calls, info). Empty routes => fall back."""
        lam = np.asarray(lam, dtype=float)
        info = {"iteration": getattr(state, "iteration", -1)}
        self._apply_stall()                      # move the step if the last query was barren
        info["stall"] = self._stall
        if self.alpha_ctrl > 0 and self._alpha is not None and self._retract is None:
            ds = self.dual_strategy
            if ds is not None and hasattr(ds, "scale"):
                ds.scale = self._alpha
            info["alpha"] = self._alpha

        # --- the proposal price
        y = lam
        if self.dual_strategy is not None:
            q = self.dual_strategy(lam, state)
            if q is not None:
                y = np.asarray(q, dtype=float)
        y = self._jitter(y)                      # only after a barren query (stall_mode)
        info["shift"] = float(np.linalg.norm(y - lam))

        # --- ONE pricing call: the pool, anchored at the price that gets perturbed
        if self.rc_std_gamma > 0 and hasattr(self.en, "rc_std_override"):
            self.en.rc_std_override = self._rc_seed
        r = self.en.enumerate(y, L=self.L, max_expansions=self.max_expansions)
        if self.rc_std_gamma > 0:
            rcv = np.asarray(r["rc"], dtype=float)
            # Only trust the seed when the pool came back FULL; a short pool means the bound
            # was already too tight (or the family is exhausted), so reset it.
            self._rc_seed = (float(rcv[min(self.L, len(rcv)) - 1] * self.rc_std_gamma)
                             if len(rcv) >= self.L else None)
            info["rc_seed"] = self._rc_seed
        calls = 1
        pool = Pool(self.en.n, r["paths"], r["rc"], r["r_next"], self.capacity,
                    self.demand, arc_tab=self.en.arc_tab,
                    n_expanded=r["n_expanded"], completed=r["completed"])
        info.update(n_pool=len(pool), delta_L=pool.delta_L,
                    exact_replay=pool.exact_replay(self.tau))
        if len(pool) == 0:
            self.stats.append(info)
            return [], [], calls, info

        # --- J draws, resolved inside the pool: no pricing call
        if self.mode == "kbest":
            cand = np.arange(min(len(pool), max(self.M, 1)))
        elif self.mode == "perturb_topm":
            smp = SingleCallSampler(tau=self.tau, J=1, noise=self.noise,
                                    sigma=self.sigma, rng=self.rng)
            e = smp.draw(self.en.d_arcs, 1)[:, 0]
            s_pert = pool.rc - self.tau * (pool.Z @ e)
            cand = np.argsort(s_pert)[:min(len(pool), max(self.M, 1))]
        else:
            smp = SingleCallSampler(tau=self.tau, J=self.J, noise=self.noise,
                                    sigma=self.sigma, rng=self.rng)
            eps = smp.draw(self.en.d_arcs, self.J)
            S = pool.rc[:, None] - self.tau * (pool.Z @ eps)
            cand = np.unique(np.argmin(S, axis=0))
        info["n_sampled"] = int(len(cand))

        # --- admission. c_x = rc_y(x) + y.a_x recovers the true cost for free.
        A = pool.A[cand]
        c = pool.rc[cand] + A @ y
        rc_lam = c - A @ lam
        rc_gate = rc_lam if self.accept in ("lambda", "all") else pool.rc[cand]
        # accept="all" keeps every pooled column, including those with rc(lambda) >= 0. They
        # cannot improve the CURRENT LP, but the pool was already paid for and the duals
        # move: a column that is "too early" now can become basic later. The caller must
        # then price at lambda EVERY iteration, because termination is no longer detectable
        # from "the proposal admitted nothing" -- see ColumnGeneration.proposal_keep_all.
        keep = (np.arange(len(rc_gate)) if self.accept == "all"
                else np.nonzero(rc_gate < self.rc_tol)[0])
        info["n_admitted"] = int(len(keep))
        # --- adm(lambda) controller: one multiplicative step per query call
        if self.alpha_ctrl > 0 and self._alpha is not None and len(rc_lam):
            adm = float((rc_lam < -self.rc_tol).mean())
            info["adm_lam"] = adm
            if adm > self.alpha_ctrl + self.ctrl_band:
                self._alpha = min(self._alpha * (1.0 + self.ctrl_gain), self.ctrl_hi)
            elif adm < self.alpha_ctrl - self.ctrl_band:
                self._alpha = max(self._alpha * (1.0 - self.ctrl_gain), self.ctrl_lo)
            self.alpha_trace.append(self._alpha)
        if len(keep) == 0:
            self.stats.append(info)
            return [], [], calls, info
        keep = keep[np.argsort(rc_gate[keep])[:self.M]]
        routes = [pool.paths[cand[i]] for i in keep]
        self.stats.append(info)
        return routes, [float(x) for x in rc_lam[keep]], calls, info


class NumericalProx:
    """Arm P1: solve `T_{lambda,tau}(y^t)` per state by stochastic ascent.

    This is the paper's own internal baseline ("replacing Delta_theta by a numerical solve
    measures the value of amortization alone"). It is charged for every pricing call it
    makes -- one enumeration per ascent step, because the pool must be re-anchored wherever
    the perturbation acts (Section 6, "the pool must be anchored where the perturbation
    acts").
    """

    def __init__(self, *, lam_prox: float, tau: float, J: int = 32, L: int = 100,
                 steps: int = 5, step_size: float = 1.0, K: Optional[int] = None,
                 noise: str = "uniform", sigma: float = 1.0,
                 max_expansions: int = 300_000, seed: int = 0):
        self.lam_prox, self.tau, self.J, self.L = float(lam_prox), float(tau), int(J), int(L)
        self.steps, self.step_size = int(steps), float(step_size)
        self.K, self.noise, self.sigma = K, noise, float(sigma)
        self.max_expansions = int(max_expansions)
        self.rng = np.random.default_rng(seed)
        self.en = None
        self.calls = 0

    def bind(self, enumerator, demand, capacity):
        self.en = enumerator
        self.demand = np.asarray(demand, dtype=float)
        self.capacity = float(capacity)
        self.K_eff = self.K or fleet_lower_bound(self.demand, self.capacity)
        return self

    def __call__(self, lam, state):
        if state is None or not getattr(state, "phase_one_done", True):
            return None
        lam = np.asarray(lam, dtype=float)
        n = len(lam)
        obj = ProximalObjective(K=self.K_eff, lam=self.lam_prox, n=n)
        smp = SingleCallSampler(tau=self.tau, J=self.J, noise=self.noise,
                                sigma=self.sigma, rng=self.rng)
        y = lam.copy()
        # dual-relative step so the ascent is scale-free (INVARIANT 2)
        u = max(float(np.abs(lam).mean()), 1e-12)
        for _ in range(self.steps):
            r = self.en.enumerate(y, L=self.L, max_expansions=self.max_expansions)
            self.calls += 1
            pool = Pool(n, r["paths"], r["rc"], r["r_next"], self.capacity, self.demand,
                        arc_tab=self.en.arc_tab)
            if len(pool) == 0:
                break
            s = smp.rescore(pool, smp.draw(self.en.d_arcs, self.J))
            g = obj.grad(y, lam, s)
            gn = float(np.linalg.norm(g))
            if gn < 1e-12:
                break
            y = y - self.step_size * u * g / gn
        return y
