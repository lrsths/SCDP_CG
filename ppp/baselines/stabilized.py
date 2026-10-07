"""Dual-stabilization baselines as alternative CG loops (plan: baselines/CG-Baseline.md).

SHARED VERBATIM with the cutting-stock repo (NCP_CG_CSP/ppp/baselines/stabilized.py): everything
problem-specific goes through the `stab_*` adapter methods of the ColumnGeneration object
(`ppp/cg/solver.py` here). Keep the two copies identical (`diff` them).

`ColumnGeneration(stabilizer=X)` hands the whole solve to `X.run(cg)`. The loops keep plain
CG's rules wherever the baseline does not change them:

  * stabilization starts after phase one; before that an iteration is plain CG;
  * each pricing call returns at most M (50) columns, as for every method;
  * heuristic -> exact escalation (when the problem has levels) is plain CG's: sticky,
    triggered when the call at the TRUE RMP dual adds nothing;
  * the LP is certified ONLY by an exact call at the true RMP dual that adds nothing (no
    Lagrangian-gap stop, no du Merle u = v = 0 stop), so every arm stops at the same LP;
  * progress means a NEW column: a pricer may hand back RMP columns at -tol, so "returned
    something" can repeat forever.

    SmoothingLoop    B1 Pessoa (mode "schedule") and B3 RLSCG(S) (mode "fallback")
    PessoaSmoothing  B1
    BoxPenaltyLoop   B2 Kraul: fixed predicted center, du Merle box, eps halving;
                     eps_rule="gap"/"farley": B3 Shen et al. (ICML 2024) ASCG, eps = the
                     relative Lagrangian gap at the stabilized dual after every call
    InteriorPointLoop IPS (Rousseau, Gendreau & Feillet 2007): price at the average of
                     random vertices of the RMP's optimal dual face (IPSFace)
    PrimalDualLoop   PDCGM (Gondzio et al. 2013): price at a well-centred eps-optimal
                     interior-point dual of the RMP, eps tied to the relative gap
"""
import time

import numpy as np

from ppp.baselines.smoothing import DualCenter, PessoaAlpha, directional_point


class StabilizedLoop:
    rc_tol = 1e-6

    def __init__(self):
        self.stats = {}
        self._it, self._iter_cb = 0, None

    # `it` is a property so that every `self.it += 1` in a loop also marks the start of a CG
    # iteration for the per-iteration trace (ppp/itertrace.py via cg.stab_iter_begin).
    @property
    def it(self):
        return self._it

    @it.setter
    def it(self, v):
        self._it = v
        if v > 0 and self._iter_cb is not None:
            self._iter_cb()

    def _sp(self, cg, pi, at):
        """stab_price, tagged: at="lam" for a call at the TRUE RMP dual, "q" anywhere else
        (it decides the timing bucket and the column source in the trace)."""
        tag = getattr(cg, "stab_tag", None)
        if tag is not None:
            tag(at)
        return cg.stab_price(pi, self.exact)

    # ---- hooks -------------------------------------------------------------------
    def reset(self, cg):
        pass

    def loop(self, cg):
        """Return (status, certified); status in done/max_iter/time_limit/master_failed."""
        raise NotImplementedError

    def on_finish(self, cg, status, certified):
        pass

    # ---- shared machinery --------------------------------------------------------
    def run(self, cg):
        self.t0 = time.perf_counter()
        self.stats = {"n_mispricing": 0, "n_sep_calls": 0}
        self.exact = not cg.stab_has_levels()
        self._iter_cb = getattr(cg, "stab_iter_begin", None)
        self.it = 0
        self.reset(cg)
        cg.stab_start()
        status, certified = self.loop(cg)
        self.on_finish(cg, status, certified)
        return cg.stab_result(status, certified, self.it, self.t0)

    def _time_up(self, cg):
        lim = cg.stab_time_limit()
        return lim > 0 and time.perf_counter() - self.t0 > lim

    def _plain_after(self, cg, cols, comp):
        """Plain CG's decision for a call made at the TRUE RMP dual.

        Returns ("added", new_idx) | ("escalated", []) | ("done", certified)."""
        new = cg.stab_absorb(cols)
        if new:
            return "added", new
        if not self.exact:
            self.exact = True
            return "escalated", []
        return "done", comp


class SmoothingLoop(StabilizedLoop):
    """pi_sep = alpha * pi_in + (1 - alpha) * pi_out around a DualCenter.

    mode "schedule" (Pessoa et al. 2018): a smoothed call whose new columns all have
    rc(pi_out) >= 0 is a mispricing; the k-th consecutive one re-prices, without re-solving
    the RMP, at alpha~ = max(0, 1 - k(1 - alpha)), down to plain pricing at pi_out. Columns
    are added only from the call that ends the sequence (all new columns of that call).

    mode "fallback" (RLSCG(S)): one smoothed call; its new columns are added whatever their
    rc(pi_out) (a mispricing is only counted); if it adds nothing, price at pi_out.

    Subclasses choose alpha (`choose_alpha`) and may track added columns (`after_add`).
    """

    def __init__(self, center, mode: str = "schedule", directional: bool = False):
        super().__init__()
        assert mode in ("schedule", "fallback")
        self.center, self.mode, self.directional = center, mode, bool(directional)

    def reset(self, cg):
        self.center.reset(cg)

    def choose_alpha(self, cg, pi_out, z, pi_in):
        raise NotImplementedError

    def end_iteration(self, cg, g_sep, pi_out, pi_in):
        pass

    def after_add(self, cg, cols, new_idx, rc_sep, pi_sep, pi_out):
        pass

    def _observe(self, cg, pi_sep, cols, rcs, comp, z):
        self.stats["n_sep_calls"] += 1
        best = cg.stab_inc([cols[int(np.argmin(rcs))]])[0] if len(rcs) else None
        return self.center.observe(pi_sep, rcs, best, comp and cg.stab_call_exact(self.exact), z)

    def _plain_step(self, cg, pi_out, cols, rcs, comp):
        kind, val = self._plain_after(cg, cols, comp)
        if kind == "added":
            self.after_add(cg, cols, val, rcs, pi_out, pi_out)
        return kind, val

    def loop(self, cg):
        while self.it < cg.max_iter:
            if self._time_up(cg):
                return "time_limit", False
            self.it += 1
            pi_out = cg.stab_rmp()
            if pi_out is None:
                return "master_failed", False
            z = cg.stab_objective()
            if not cg.stab_phase_one_done():
                cols, rcs, comp = self._sp(cg, pi_out, "lam")
                kind, val = self._plain_after(cg, cols, comp)
                if kind == "done":
                    return "done", val
                continue
            pi_in, g_in = self.center.in_point(cg)
            alpha = float(self.choose_alpha(cg, pi_out, z, pi_in))
            if self.mode == "schedule":
                res = self._schedule(cg, pi_out, pi_in, g_in, alpha, z)
            else:
                res = self._fallback(cg, pi_out, pi_in, alpha, z)
            if res is not None:
                return res
        return "max_iter", False

    def _sep_point(self, pi_out, pi_in, g_in, a, first):
        if pi_in is None or a <= 0.0:
            return pi_out                       # the true dual itself, bit for bit
        if first and self.directional:
            return directional_point(pi_in, pi_out, g_in, a)
        return a * pi_in + (1.0 - a) * pi_out

    def _schedule(self, cg, pi_out, pi_in, g_in, alpha, z):
        k, g_sep = 0, None
        while True:
            a = alpha if k == 0 else max(0.0, 1.0 - k * (1.0 - alpha))
            pi_sep = self._sep_point(pi_out, pi_in, g_in, a, k == 0)
            cols, rcs, comp = self._sp(cg, pi_sep, "lam" if pi_sep is pi_out else "q")
            g = self._observe(cg, pi_sep, cols, rcs, comp, z)
            if k == 0:
                g_sep = g
            if pi_sep is pi_out:
                kind, val = self._plain_step(cg, pi_out, cols, rcs, comp)
                if kind == "done":
                    return "done", val
                break
            cand, seen = [], []
            for j, c in enumerate(cols):
                if not cg.stab_known(c) and not any(np.array_equal(c, s) for s in seen):
                    seen.append(c)
                    cand.append(j)
            if cand:
                sub = [cols[j] for j in cand]
                rc_out = rcs[cand] + cg.stab_inc(sub) @ (pi_sep - pi_out)
                if float(rc_out.min()) < -self.rc_tol:
                    new = cg.stab_absorb(sub)
                    self.after_add(cg, sub, new, rcs[cand], pi_sep, pi_out)
                    break
            self.stats["n_mispricing"] += 1
            k += 1
            if self._time_up(cg):
                return "time_limit", False
        self.end_iteration(cg, g_sep, pi_out, pi_in)
        return None

    def _fallback(self, cg, pi_out, pi_in, alpha, z):
        pi_sep = self._sep_point(pi_out, pi_in, None, alpha, False)
        cols, rcs, comp = self._sp(cg, pi_sep, "lam" if pi_sep is pi_out else "q")
        g = self._observe(cg, pi_sep, cols, rcs, comp, z)
        if pi_sep is pi_out:
            kind, val = self._plain_step(cg, pi_out, cols, rcs, comp)
            self.end_iteration(cg, g, pi_out, pi_in)
            return ("done", val) if kind == "done" else None
        new = cg.stab_absorb(cols)
        if new:
            sub = [cols[j] for j in new]
            rc_out = rcs[new] + cg.stab_inc(sub) @ (pi_sep - pi_out)
            if float(rc_out.min()) >= -self.rc_tol:
                self.stats["n_mispricing"] += 1
            self.after_add(cg, cols, new, rcs, pi_sep, pi_out)
            self.end_iteration(cg, g, pi_out, pi_in)
            return None
        cols, rcs, comp = self._sp(cg, pi_out, "lam")
        self._observe(cg, pi_out, cols, rcs, comp, z)
        kind, val = self._plain_step(cg, pi_out, cols, rcs, comp)
        self.end_iteration(cg, g, pi_out, pi_in)
        return ("done", val) if kind == "done" else None


class PessoaSmoothing(SmoothingLoop):
    """B1: Wentges center + adaptive alpha (+ directional smoothing) + mispricing schedule.

    `directional=False` is the paper's CVRP setting, True its cutting-stock setting.
    `alpha_fixed` freezes alpha (alpha_fixed=0 reproduces plain CG; identity check).
    """

    def __init__(self, directional: bool = False, alpha0: float = 0.5, alpha_fixed=None):
        super().__init__(DualCenter(), mode="schedule", directional=directional)
        self.rule = PessoaAlpha(alpha0)
        self.alpha_fixed = alpha_fixed

    def reset(self, cg):
        super().reset(cg)
        self.rule.reset()
        self.alpha_trace = []

    def choose_alpha(self, cg, pi_out, z, pi_in):
        a = self.rule.alpha if self.alpha_fixed is None else float(self.alpha_fixed)
        self.alpha_trace.append(a)
        return a

    def end_iteration(self, cg, g_sep, pi_out, pi_in):
        if self.alpha_fixed is None:
            self.rule.update(g_sep, pi_out, pi_in)

    def on_finish(self, cg, status, certified):
        tr = self.alpha_trace
        self.stats.update(alpha_mean=float(np.mean(tr)) if tr else 0.0,
                          n_bound_violations=self.center.n_bound_violations)


class BoxPenaltyLoop(StabilizedLoop):
    """B2 (Kraul et al. 2023): du Merle box penalty around a FIXED center.

    center_fn(cg) -> dual, computed once after phase one (a predictor; its time goes through
    `cg.stab_model_time`). Each iteration prices at the penalized RMP's row duals; a new column
    keeps eps, none halves it (below eps0 * eps_min_frac it becomes 0, the plain RMP). At
    eps = 0 the loop is plain CG, which escalates and certifies. `center="prev"` is Kraul's
    classical control: the center follows the previous iteration's dual. eps0 = 0 never
    enables the box (identity check).
    """

    # eps_min_frac: eps becomes 0 (plain CG) below eps0 * this. 1/8 -- three halvings, not
    # five -- beat the old 1/32 on the X subset at EVERY column cap and on EVERY instance
    # (30/30): geomean iterations 0.282->0.268 at K=50, 0.371->0.344 at K=500, 0.412->0.380 at
    # K=1000, with CG seconds 7-8% better, and it costs nothing. What matters is the TOTAL
    # time spent stabilized, not the halving cadence: making the stall rule fire sooner
    # (stall=3) lost at 2 of the 3 caps. It also beats the adm-feedback controller that
    # motivated the search (0.351/0.574 at K=500) without any extra solve.
    def __init__(self, center_fn=None, eps0: float = 0.01, eps_min_frac: float = 1.0 / 8,
                 center: str = "pred", recenter: bool = False, diag_fn=None,
                 eps_relative: bool = False, stall_k: int = 0, stall_tol: float = 1e-4,
                 eps_rule: str = "halve", eps_cut: float = 0.01,
                 adm_target: float = 0.85, adm_gain: float = 0.25, adm_every: int = 5,
                 adm_lo: float = 1e-3, adm_hi: float = 1.0):
        super().__init__()
        assert center in ("pred", "prev")
        self.center_fn, self.eps0 = center_fn, float(eps0)
        self.eps_min_frac, self.center_mode = float(eps_min_frac), center
        # recenter: recompute the center EVERY iteration (only possible with a
        # state-conditioned predictor; Kraul's is instance-level and frozen).
        #   "solve" (or True)  move the center, then RE-SOLVE before pricing: 2 LP solves per
        #                      iteration, the priced dual reflects this iteration's center
        #   "lag"              compute the next center from THIS iteration's dual right after
        #                      pricing (before the new columns invalidate the LP solution);
        #                      the next iteration's single solve uses it: 1 LP solve/iter
        self.recenter = {True: "solve", False: False}.get(recenter, recenter)
        assert self.recenter in (False, "solve", "lag")
        # diag_fn(loop, cg, pi, center, cols, rcs, eps) is called once per penalized
        # iteration BEFORE the columns are absorbed; it is problem-specific (it needs the
        # unpenalized dual), so it lives outside this shared file.
        self.diag_fn = diag_fn
        # eps_relative: box width eps_i = eps * b_i. du Merle's eps is in RHS units; with a
        # scalar eps and b_i = 1 (bin-packing families) a slack u_i <= eps can cover a row by
        # itself. CVRP has b = 1, so this changes nothing there.
        self.eps_relative = bool(eps_relative)
        # stall_k > 0: ALSO halve eps when the penalized objective has not improved on its best
        # (since the last eps change) by more than stall_tol (relative) for stall_k iterations.
        # du Merle's rule halves only when the pricer returns nothing new; with a MOVING center
        # that sits above the dual the pricer never runs dry, so the rule never fires even
        # after the pool is LP-optimal (CVRPTW LIGHT C201: optimal at it 64, max_iter 3000).
        # The penalized objective is free (the LP was just solved). 0 = du Merle / Kraul as is.
        self.stall_k, self.stall_tol = int(stall_k), float(stall_tol)
        # eps_rule: how eps moves after a penalized call.
        #   "halve"   du Merle / Kraul (B2): keep eps on a new column, halve it otherwise.
        #   "farley"  Shen et al. (ICML 2024) ASCG exactly (their test/src/CG.cpp): after EVERY
        #             call eps = c*/(c* - 1) for c* < 0 (0 otherwise) with c* the min reduced
        #             cost at the stabilized dual -- the relative Farley gap 1 - LB/b'pi with
        #             LB = b'pi/(1 - c*). Valid for unit column costs (graph colouring, CSP).
        #   "gap"     the same rule for general costs: eps = -K c* / b'pi, K = cg.stab_K (a
        #             valid bound on sum x*, as for B1); equals "farley" when K = LB.
        # Below eps_cut (0.01 in ASCG) the loop turns into plain CG. A call that adds nothing
        # new at c* < 0 (returned columns already in the master) also halves eps, so the
        # loop cannot repeat the same penalized master.
        #   "adm"     adm(lambda) feedback on the WIDTH, keeping our moving centre. eps is
        #             how hard the penalized dual is pulled to the centre, so a low admissible
        #             share means the centre is being trusted too much: shrink eps. This is
        #             ASCG's idea (set the width from a measured quantity, not a schedule)
        #             WITHOUT its formula -- porting `gap` onto a recomputed centre fails
        #             (+79% iterations) because c* then mixes "distance to optimality" with
        #             "how far the centre just moved", a positive feedback. adm(lambda) does
        #             not have that coupling, but it is not free here: it needs the
        #             unpenalized dual, sampled every `adm_every` penalized calls.
        assert eps_rule in ("halve", "farley", "gap", "adm")
        self.eps_rule, self.eps_cut = eps_rule, float(eps_cut)
        self.adm_target, self.adm_gain, self.adm_every = (float(adm_target), float(adm_gain),
                                                          max(int(adm_every), 1))
        self.adm_lo, self.adm_hi = float(adm_lo), float(adm_hi)
        self._adm_n, self.adm_secs = 0, 0.0
        self.model_secs = 0.0

    def _center_time(self, cg, dt):
        """Charge the center's time to the baseline-model bucket -- unless the center times
        itself (CVRP GuideCenter: its PredictorStrategy is already counted as QP + GNN by
        ppp/timing.py, and charging it again double-counted it)."""
        if not getattr(self.center_fn, "self_timed", False):
            cg.stab_model_time(dt)

    def _stalled(self, z) -> bool:
        """Count iterations without a new best penalized objective; True at stall_k."""
        if self.stall_k <= 0:
            return False
        if (not np.isfinite(self._z_best)
                or z < self._z_best - self.stall_tol * max(abs(self._z_best), 1.0)):
            self._z_best, self._n_stall = z, 0
            return False
        self._n_stall += 1
        return self._n_stall >= self.stall_k

    def loop(self, cg):
        eps, enabled = self.eps0, False
        self._z_best, self._n_stall = float("inf"), 0
        self.stats["eps_final"] = eps
        m = cg.master
        rhs = np.asarray(cg.stab_rhs(), dtype=float)
        width = (lambda e: e * rhs) if self.eps_relative else (lambda e: e)
        while self.it < cg.max_iter:
            if self._time_up(cg):
                return "time_limit", False
            self.it += 1
            pi = cg.stab_rmp()
            if pi is None:
                return "master_failed", False
            if cg.stab_phase_one_done() and self.eps0 > 0 and not enabled:
                t0 = time.perf_counter()
                c = pi if self.center_mode == "prev" else np.asarray(self.center_fn(cg), float)
                dt = time.perf_counter() - t0
                self.model_secs += dt
                self._center_time(cg, dt)
                m.enable_box(c, width(eps))
                enabled = True
                pi = cg.stab_rmp()
                if pi is None:
                    return "master_failed", False
            if enabled and self.recenter == "solve" and eps > 0.0 and self.center_fn is not None:
                t0 = time.perf_counter()
                c = center = np.asarray(self.center_fn(cg), dtype=float)
                dt = time.perf_counter() - t0
                self.model_secs += dt
                self._center_time(cg, dt)
                m.set_box_center(c)
                pi = cg.stab_rmp()
                if pi is None:
                    return "master_failed", False
            cols, rcs, comp = self._sp(cg, pi, "q" if (enabled and eps > 0.0) else "lam")
            if self.diag_fn is not None and enabled and eps > 0.0:
                self.diag_fn(self, cg, pi, locals().get("center"), cols, rcs, eps)
            if not enabled or eps <= 0.0:
                kind, val = self._plain_after(cg, cols, comp)
                if kind == "done":
                    return "done", val
                continue
            self.stats["n_sep_calls"] += 1
            # the LP that priced pi; read it before set_box_center / absorb modify the model
            # (Gurobi drops solution attributes on any model change)
            z_pen = cg.stab_objective()
            if self.recenter == "lag" and self.center_fn is not None:
                t0 = time.perf_counter()
                c = np.asarray(self.center_fn(cg), dtype=float)
                dt = time.perf_counter() - t0
                self.model_secs += dt
                self._center_time(cg, dt)
                m.set_box_center(c)             # takes effect at the NEXT solve
            if self.eps_rule == "adm":
                new = cg.stab_absorb(cols)
                self._adm_n += 1
                if len(cols) and self._adm_n % self.adm_every == 0:
                    from ppp.baselines.guide_center import BoxDiagnostics
                    t0 = time.perf_counter()
                    lam = BoxDiagnostics._plain_dual(cg)
                    inc = cg.stab_inc(cols)
                    rc_lam = np.asarray(rcs, float) + inc @ (np.asarray(pi, float) - lam)
                    dt = time.perf_counter() - t0
                    self.adm_secs += dt
                    self.model_secs += dt
                    adm = float(np.mean(rc_lam < -1e-6))
                    if adm > self.adm_target + 0.05:
                        eps = min(eps * (1.0 + self.adm_gain), self.adm_hi)
                    elif adm < self.adm_target - 0.05:
                        eps = max(eps * (1.0 - self.adm_gain), self.adm_lo)
                    self.stats["adm_mean"] = adm
                    self.stats["adm_secs"] = self.adm_secs
                if not new:                      # never re-solve an identical penalized master
                    eps *= 0.5
                if eps < self.adm_lo:
                    eps = 0.0
                m.set_box_eps(width(eps))
                self.stats["eps_final"] = eps
                continue
            if self.eps_rule != "halve":
                z_sp = min(0.0, float(np.min(rcs))) if len(cols) else 0.0
                new = cg.stab_absorb(cols)
                if z_sp >= -1e-6:
                    e = 0.0
                elif self.eps_rule == "farley":
                    e = z_sp / (z_sp - 1.0)
                else:
                    e = -float(cg.stab_K(abs(z_pen))) * z_sp / max(float(rhs @ pi), 1e-9)
                e = min(e, 1.0)
                if not new:
                    e = min(e, 0.5 * eps)
                eps = 0.0 if e < self.eps_cut else e
                m.set_box_eps(width(eps))
                self.stats["eps_final"] = eps
                self.stats["n_eps_updates"] = self.stats.get("n_eps_updates", 0) + 1
                continue
            if cg.stab_absorb(cols):
                if self.center_mode == "prev":
                    m.set_box_center(pi)
                if not self._stalled(z_pen):
                    continue
                self.stats["n_stall_halvings"] = self.stats.get("n_stall_halvings", 0) + 1
            self._z_best, self._n_stall = float("inf"), 0
            eps *= 0.5
            if eps < self.eps0 * self.eps_min_frac:
                eps = 0.0
            m.set_box_eps(width(eps))
            self.stats["eps_final"] = eps
            self.stats["n_eps_halvings"] = self.stats.get("n_eps_halvings", 0) + 1
        return "max_iter", False


class PrimalDualLoop(StabilizedLoop):
    """PDCGM: Gondzio, Gonzalez-Brevis & Munari (2013), "New developments in the primal-dual
    column generation technique", EJOR 224(1):41-51 (Algorithm 1); defaults as in Gondzio et
    al. (2016), Math. Prog. Comp. 8:47-82 (eps starts at 0.5, D = 10).

    Each iteration solves the RMP only to a relative primal-dual gap eps with a primal-dual
    interior point method -- the point is well-centred, NOT a vertex -- and prices at its
    dual u. With kappa >= sum of an optimal primal (cg.stab_K, as for B1) Lemma 3.2 gives the
    lower bound b'u + kappa * z_SP(u) for ANY such u, so
        UB = min c'lambda~,  LB = max b'u + kappa z_SP,  gap = (UB - LB) / (1e-10 + |UB|),
        eps = min(eps_max, gap / D).
    Implementation deviations, all forced by this framework:
      * the interior point solver is Gurobi barrier with Crossover=0 and BarConvTol=eps
        (`cg.stab_rmp_ipm`), which has no warm start -- PDCGM's HOPDM re-uses a stored
        well-centred iterate, so our RMP seconds overstate PDCGM's;
      * a heuristic call (LIGHT) is no valid bound: it steers eps (as ASCG does with
        heuristic pricing) but never enters LB; when it adds nothing the level escalates to
        exact, sticky, as in plain CG;
      * termination: once the VALID gap is below delta (paper default 1e-6), or the exact
        oracle adds nothing new at `idle_max` consecutive interior points, the loop hands
        over to plain CG, which certifies at the true RMP dual like every other arm (see the
        module docstring). The idle rule is needed because Gurobi's barrier stalls at a
        relative gap of ~1e-5 (n=35: every run hit max_iter with gap 1e-6..1e-4), and an
        interior dual prices slightly-negative columns that are already in the master, so
        Lemma 3.3's "tighten eps and re-solve" never reaches delta.
    """

    def __init__(self, D: float = 10.0, eps_max: float = 0.5, eps0: float = 0.5,
                 delta: float = 1e-6, eps_floor: float = 1e-9, idle_max: int = 2):
        super().__init__()
        self.D, self.eps_max, self.eps0 = float(D), float(eps_max), float(eps0)
        self.delta, self.eps_floor, self.idle_max = float(delta), float(eps_floor), int(idle_max)

    def loop(self, cg):
        eps, UB, LB, lb_heur, pd = self.eps0, float("inf"), -float("inf"), -float("inf"), True
        idle = 0
        b = np.asarray(cg.stab_rhs(), dtype=float)
        self.stats.update({"n_pd_calls": 0, "n_ipm_fail": 0, "eps_final": eps})
        while self.it < cg.max_iter:
            if self._time_up(cg):
                return "time_limit", False
            self.it += 1
            if pd and cg.stab_phase_one_done():
                r = cg.stab_rmp_ipm(max(eps, self.eps_floor))
                if r is None:                       # barrier failed: plain CG from here on
                    self.stats["n_ipm_fail"] += 1
                    pd = False
                    self.stats["handover_it"] = self.it
                else:
                    u, z_ub = r
                    UB = min(UB, float(z_ub))
                    cols, rcs, comp = self._sp(cg, u, "q")
                    self.stats["n_pd_calls"] += 1
                    z_sp = min(0.0, float(np.min(rcs))) if len(cols) else 0.0
                    lb = float(b @ u) + float(cg.stab_K(UB)) * z_sp
                    valid = comp and cg.stab_call_exact(self.exact)
                    if valid:
                        LB = max(LB, lb)
                    else:
                        lb_heur = max(lb_heur, lb)
                    gap = (UB - (LB if valid else max(LB, lb_heur))) / (1e-10 + abs(UB))
                    eps = min(self.eps_max, max(gap, 0.0) / self.D)
                    self.stats["eps_final"] = eps
                    gap_valid = (UB - LB) / (1e-10 + abs(UB))
                    self.stats["gap_final"] = gap_valid
                    if cg.stab_absorb(cols):
                        idle = 0
                        if gap_valid < self.delta:
                            pd = False
                            self.stats["handover_it"] = self.it
                        continue
                    if not self.exact:              # heuristic found nothing new: escalate
                        self.exact, lb_heur = True, -float("inf")
                        continue
                    idle += 1
                    if gap_valid < self.delta or eps <= self.eps_floor or idle >= self.idle_max:
                        pd = False                  # hand over to plain CG to certify
                        self.stats["handover_it"] = self.it
                    continue
            pi = cg.stab_rmp()                      # plain CG: phase one and the handover
            if pi is None:
                return "master_failed", False
            cols, rcs, comp = self._sp(cg, pi, "lam")
            kind, val = self._plain_after(cg, cols, comp)
            if kind == "done":
                return "done", val
        return "max_iter", False


class IPSFace:
    """The optimal dual face of the RMP (Rousseau, Gendreau & Feillet 2007), kept as ONE
    persistent LP over pi across CG iterations: the pool only grows, so each iteration adds
    the new columns as rows a_r'pi <= c_r, flips the senses of the rows whose column is in
    the RMP solution (y_r > 0 -> '='), and fixes pi_i = 0 on rows with slack; then the 2 *
    n_dirs objectives u'pi (max and min) are solved warm-started. `sample` returns their
    average, or None when the face is numerically empty (caller prices at the RMP dual)."""

    def __init__(self, n, tol: float = 1e-9):
        import gurobipy as gp
        self.gp = gp
        self.env = gp.Env(empty=True)
        self.env.setParam("OutputFlag", 0)
        self.env.start()
        self.m = gp.Model(env=self.env)
        self.m.Params.Threads = 1
        self.pi = self.m.addMVar(n, lb=0.0)
        self.rows, self.sense, self.n, self.tol = [], np.zeros(0, dtype="<U1"), n, tol

    def close(self):
        self.m.dispose()
        self.env.dispose()

    def sample(self, A, c, y, rhs, n_dirs, rng):
        import scipy.sparse as sp
        from gurobipy import GRB
        A = np.asarray(A, dtype=float)
        c, y, rhs = (np.asarray(v, dtype=float) for v in (c, y, rhs))
        L0, L = len(self.rows), A.shape[0]
        if L > L0:
            mc = self.m.addMConstr(sp.csr_matrix(A[L0:L]), self.pi, "<", c[L0:L])
            self.rows.extend(mc.tolist())
            self.sense = np.concatenate([self.sense, np.full(L - L0, "<")])
        want = np.where(y[:L] > self.tol, "=", "<")
        chg = np.nonzero(want != self.sense)[0]
        if len(chg):
            self.m.setAttr("Sense", [self.rows[i] for i in chg], want[chg].tolist())
            self.sense[chg] = want[chg]
        slack = (A.T @ y) > rhs + 1e-6
        self.pi.UB = np.where(slack, 0.0, GRB.INFINITY)
        pts = []
        for _ in range(int(n_dirs)):
            u = rng.uniform(0.0, 1.0, self.n)
            for sense in (GRB.MAXIMIZE, GRB.MINIMIZE):
                self.m.setObjective(u @ self.pi, sense)
                self.m.optimize()
                if self.m.Status == GRB.OPTIMAL:
                    pts.append(np.asarray(self.pi.X, dtype=float))
        return np.mean(pts, axis=0) if pts else None


class InteriorPointLoop(StabilizedLoop):
    """IPS: Rousseau, Gendreau & Feillet (2007), "Interior point stabilization for column
    generation", Oper. Res. Lett. 35(5):660-668. Each iteration solves the RMP, takes the
    average of 2 * n_dirs = 20 vertices of its optimal dual face (`IPSFace`; the paper's 20
    points, u from U(0,1), both senses) and prices THERE. That point is itself an optimal
    RMP dual, so a call there that adds nothing is the paper's stopping test; to keep this
    module's single certification rule, the exact empty call is confirmed once more at the
    solver's own dual before stopping. The face LPs are charged to model time
    (cg.stab_model_time) and counted in stats["ips_secs"]."""

    def __init__(self, n_dirs: int = 10, seed: int = 0):
        super().__init__()
        self.n_dirs, self.seed = int(n_dirs), int(seed)

    def loop(self, cg):
        self.stats.update({"ips_secs": 0.0, "n_ips": 0, "n_ips_fail": 0})
        self._face = None
        try:
            return self._run(cg, np.random.default_rng(self.seed))
        finally:
            if self._face is not None:
                self._face.close()
                self._face = None

    def _run(self, cg, rng):
        while self.it < cg.max_iter:
            if self._time_up(cg):
                return "time_limit", False
            self.it += 1
            lam = cg.stab_rmp()
            if lam is None:
                return "master_failed", False
            if not cg.stab_phase_one_done():
                cols, rcs, comp = self._sp(cg, lam, "lam")
                kind, val = self._plain_after(cg, cols, comp)
                if kind == "done":
                    return "done", val
                continue
            t0 = time.perf_counter()
            A, c, y, rhs = cg.stab_face()
            if self._face is None:
                self._face = IPSFace(A.shape[1])
            pi = self._face.sample(A, c, y, rhs, self.n_dirs, rng)
            dt = time.perf_counter() - t0
            cg.stab_model_time(dt)
            self.stats["ips_secs"] += dt
            self.stats["n_ips"] += 1
            if pi is None:
                self.stats["n_ips_fail"] += 1
                pi = lam
            cols, rcs, comp = self._sp(cg, pi, "lam" if pi is lam else "q")
            if cg.stab_absorb(cols):
                continue
            if not self.exact:                      # heuristic empty at pi: escalate
                self.exact = True
                continue
            cols, rcs, comp = self._sp(cg, lam, "lam")
            kind, val = self._plain_after(cg, cols, comp)
            if kind == "done":
                return "done", val
        return "max_iter", False
