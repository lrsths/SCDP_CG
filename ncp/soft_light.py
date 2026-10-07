"""Component A (Route C), soft LIGHT backend: a differentiable training-side surrogate for
RouteOpt's LIGHT *heuristic* pricing (soft_light.md).

The Bellman backends in :mod:`ncp.soft_pricer` (``elementary_rollout`` / ``chunked_elementary`` /
``visitcap_equilibrated``) mirror RouteOpt's **EXACT** pricing level (full forward/backward
labeling with dominance). RouteOpt also runs two cheaper *heuristic* levels first
(``solveLPInLabeling`` -> LIGHT, then HEAVY). LIGHT = bucket-graph labeling with **no dominance**,
keeping the **top-B routes by reduced cost** (``MaxNumRoutesInLighterHeur``). This module is the
training-time differentiable analogue of LIGHT: a **label beam** (NOT a Bellman value function,
NOT the ``(n+1, Q+1, n)`` tensor) that, under the current dual ``q``, produces a route pool and
emits ``B`` soft / straight-through columns per pricing step.

Differentiability split (soft_light.md Parts C-E):
  * the **beam** (label extension, top-k pruning, route-pool membership) runs under ``no_grad``
    with a DETACHED ``q`` -- the hard top-k boundary is intentionally not differentiated (this is a
    straight-through estimator, not RL / ES / black-box optimization);
  * the **route scores** are recomputed AFTER the beam from the constant route pool and the LIVE
    ``q``: ``rc = c_pool - A_pool @ q`` (q ATTACHED, ``A_pool``/``c_pool`` constant), then
    ``z = _route_logits(rc, scale, tau_route)`` -- the negative reduced cost made SCALE-INVARIANT by
    dividing by its own detached spread (so ``tau_route`` is a dimensionless temperature that
    transfers across instance sizes; see :func:`_route_logits`). This linear-in-q term is the entire
    gradient path from SoftRMP back into ``q`` (hence into the GNN). So there is NO large autograd
    graph -- no checkpointing needed.

Two batch-addition modes:
  * ``top_b``        -- the ``B`` lowest-reduced-cost routes (batch-level match to LIGHT top-B
    writing). Each soft column re-weights the pool excluding previously hard-selected routes.
  * ``part2_diverse`` -- ``B`` non-redundant routes via a sequential coverage discount
    ``penalty = gamma_div * (A_pool @ covered)`` (a Python "Part-II-style" construct; RouteOpt LIGHT
    itself only does top-B-by-rc).

Conventions match :func:`ncp.soft_pricer.soft_price_elem`: depot = node 0, customers 1..n, sink =
n+1; scores use NORMALIZED distance ``duv = dist/scale`` and ``qn = q/scale``; ``c_hat`` uses the
TRUE distance. The beam uses the TRUE integer demand / capacity Q (it ignores ``q_cap``: that is a
Bellman-memory knob, and the beam's cost is O(L * beam * branch), independent of Q -- using the true
Q guarantees decoded routes are genuinely capacity-feasible).
"""

from __future__ import annotations

import numpy as np
import torch

# Mask value for excluded routes in the route-selection softmax. Finite (not -inf) so the softmax
# gradient never NaNs; exp(-1e30) underflows to exactly 0 so masked routes are inert.
_NEG = -1e30


class _Label:
    """A partial route in the beam. ``score``/``cost`` are detached Python floats (the beam is
    non-differentiable); ``vis`` is a numpy bool array of visited customers (0-based) for vectorized
    elementary filtering; ``path`` is the customer sequence (0-based) for decoding / dedup."""

    __slots__ = ("end", "load", "score", "cost", "vis", "path")

    def __init__(self, end, load, score, cost, vis, path):
        self.end = end          # endpoint NODE (0 = depot, 1..n = customer node = cust_idx + 1)
        self.load = load        # cumulative integer load
        self.score = score      # detached partial score = sum(qn[j] - duv[u,j]) = -partial_rc_norm
        self.cost = cost        # detached partial TRUE cost (depot -> ... -> endpoint)
        self.vis = vis          # visited customers as a numpy bool array (n,)
        self.path = path        # tuple of 0-based customer indices, in visit order


def build_light_graph(d_true, demand, capacity, n, mode, knn=None, graph=None):
    """Per-node successor candidate lists (0-based customer indices reachable from each node 0..n).

    * ``dense``  (default, real states): every customer (capacity / self / visited are filtered
      dynamically during the beam) -- the same feasible support the Bellman pricer uses, NOT kNN.
    * ``knn``    (opt-in speed knob): the ``knn`` nearest customers to each node by true distance.
    * ``synthetic_light_graph`` (tests only): an explicit ``graph`` (list/dict node -> customers).
    * ``routeopt`` (reserved): raises -- the real RouteOpt bucket graph is not exported to Python.
    """
    if mode == "dense":
        allc = np.arange(n, dtype=np.int64)
        return [allc] * (n + 1)                      # read-only; one shared array is fine
    if mode == "knn":
        K = int(knn) if knn else min(n, 16)
        succ = []
        for u in range(n + 1):
            order = np.argsort(d_true[u], kind="stable")     # nearest customers first
            sel = [int(j) for j in order if not (u >= 1 and int(j) == u - 1)][:K]
            succ.append(np.array(sel, dtype=np.int64))
        return succ
    if mode == "synthetic_light_graph":
        if graph is None:
            raise ValueError("graph_mode='synthetic_light_graph' requires graph= (node -> customers)")
        succ = []
        for u in range(n + 1):
            cand = graph[u] if isinstance(graph, (list, tuple)) else graph.get(u, [])
            succ.append(np.array([int(j) for j in cand], dtype=np.int64))
        return succ
    if mode == "routeopt":
        raise RuntimeError(
            "soft_light_beam requires RouteOpt LIGHT graph fields in PricingState "
            "(graph_mode='routeopt' is not exported to Python yet -- use 'dense' or 'knn')")
    raise ValueError(f"unknown graph_mode {mode!r}")


def _beam_into(routes, qn, duv, dsink, d_true, dsink_true, dem, Q, n, succ,
               beam_width, maxlen, counts):
    """One detached forward beam at dual ``qn``, emitting return-to-depot routes into the shared
    ``routes`` dict (path -> best (rscore, rcost)) and accumulating ``counts`` in place.

    Load-bucketed forward sweep ``b = 0..Q``: every customer extension raises the load by
    ``d_j >= 1``, so children land in strictly higher buckets -- by the time bucket ``b`` is
    processed all its labels are present (finite, no fixed-point). Each bucket is pruned to
    ``beam_width`` by detached partial score; each surviving label emits its return-to-depot route
    and extends along the LIGHT graph. When called once (single dual) this is the original LIGHT
    beam; calling it for several duals into the same ``routes`` dict unions their pools."""
    buckets = {0: [_Label(0, 0, 0.0, 0.0, np.zeros(n, dtype=bool), ())]}   # depot root at load 0
    for b in range(Q + 1):
        labels = buckets.get(b)
        if not labels:
            continue
        if len(labels) > beam_width:                       # LIGHT prune: top-k by detached score
            labels.sort(key=lambda L: L.score, reverse=True)
            labels = labels[:beam_width]
        counts["num_kept"] += len(labels)
        for L in labels:
            if L.path:                                     # emit return-to-depot route (skip empty root)
                rscore = L.score - dsink[L.end]            # add return arc (no dual reward) -> -rc_norm
                rcost = L.cost + dsink_true[L.end]
                counts["num_emitted"] += 1
                prev = routes.get(L.path)
                if prev is None or rscore > prev[0]:       # keep best-across-duals partial score
                    routes[L.path] = (rscore, rcost)
            if maxlen is not None and len(L.path) + 1 > maxlen:
                continue
            cand = succ[L.end]
            if cand.size == 0:
                continue
            new_load = L.load + dem[cand]
            ok = (new_load <= Q) & ~L.vis[cand]            # capacity + elementary (covers self-loop)
            cok = cand[ok]
            if cok.size == 0:
                continue
            nlok = new_load[ok]
            add_score = qn[cok] - duv[L.end, cok]
            add_cost = d_true[L.end, cok]
            counts["num_expanded"] += int(cok.size)
            for t in range(cok.size):
                j = int(cok[t])
                child_vis = L.vis.copy()
                child_vis[j] = True
                child = _Label(j + 1, int(nlok[t]),
                               L.score + float(add_score[t]),
                               L.cost + float(add_cost[t]),
                               child_vis,
                               L.path + (j,))
                buckets.setdefault(child.load, []).append(child)
        buckets.pop(b, None)            # free this bucket; children already moved to higher buckets


def _run_light_beam(qn_list, duv, dsink, d_true, dsink_true, dem, Q, n, succ,
                    beam_width, route_pool_size, maxlen):
    """Build the CONSTANT route pool by UNIONING detached forward beams over one or more duals.

    ``qn_list`` is a list of normalized dual vectors (each ``(n,)``). A single dual reproduces the
    original LIGHT beam; several (the min-norm anchor ``lam0`` + the GNN query ``q`` + optional
    face-spanning duals) union their emitted routes -- the pricer analogue of min-norm
    canonicalization, making the candidate pool robust to WHICH vertex of the degenerate
    optimal-dual face is priced. The pool is re-scored at the LIVE ``q`` downstream, so the fact
    that ``rscore`` is not comparable across duals only affects the ``route_pool_size`` truncation
    (second order); the cap is scaled by the bank size so each dual keeps its share. Returns
    ``(A_pool (M,n) 0/1, c_pool (M,) true cost, seqs, counts)`` or ``(None, None, [], counts)``."""
    routes = {}                                            # path tuple -> (route_score, true_cost)
    counts = {"num_expanded": 0, "num_kept": 0, "num_emitted": 0, "num_pool": 0}
    for qn in qn_list:
        _beam_into(routes, qn, duv, dsink, d_true, dsink_true, dem, Q, n, succ,
                   beam_width, maxlen, counts)
    if not routes:
        return None, None, [], counts
    cap = int(route_pool_size) * max(1, len(qn_list))      # keep each dual's share of the union
    items = sorted(routes.items(), key=lambda kv: kv[1][0], reverse=True)[:cap]
    M = len(items)
    A_pool = np.zeros((M, n), dtype=np.float64)
    c_pool = np.zeros(M, dtype=np.float64)
    seqs = []
    for r, (path, (rscore, rcost)) in enumerate(items):
        A_pool[r, list(path)] = 1.0
        c_pool[r] = rcost
        seqs.append(path)
    counts["num_pool"] = M
    return A_pool, c_pool, seqs, counts


def _route_logits(rc, scale_f, tau_r):
    """Scale-invariant route logits ``z`` (higher = lower rc = better).

    ``z = -(rc/scale)`` normalized by its own (DETACHED) spread, then divided by the dimensionless
    temperature ``tau_r``. The std-normalization is what makes ``tau_route`` transfer across instance
    scales: without it ``z``-spread ``= (rc/scale spread)/tau_route`` blows up at X-set (``rc/scale``
    spread ~ O(10-30)) so the selection softmax saturates to one-hot and the gradient into ``q``
    vanishes (~1e-19, measured); with it ``std(z) = 1/tau_r`` at every scale, so a single
    ``tau_route`` (~0.1-0.3) gives a healthy non-saturated softmax at both n=35 and X-set. The
    spread is DETACHED, so ``q``'s gradient still flows through the numerator (the main
    differentiable path is never detached)."""
    z_center = -(rc / scale_f)
    if z_center.numel() > 1:
        spread = z_center.detach().std().clamp(min=1e-9)
    else:
        spread = torch.ones((), dtype=z_center.dtype, device=z_center.device)
    return (z_center / spread) / tau_r


def _gumbel_like(z):
    """Standard Gumbel noise ``-log(-log U)`` shaped like ``z`` (detached: it perturbs the
    SELECTION only, never ``q``'s gradient path). Because ``z`` already carries the ``1/tau_route``
    scale (:func:`_route_logits`), adding unit-scale Gumbel makes ``tau_route`` the exploration
    temperature for free: small tau_route -> sharp z -> near-deterministic top-B; larger tau_route
    -> flatter z -> the noise samples more of the pool."""
    u = torch.rand_like(z).clamp_(1e-9, 1.0 - 1e-9)
    return -torch.log(-torch.log(u))


def _select_top_b(z, A_pool, c_pool, B, forward, gumbel=False):
    """top_b (soft_light.md Part E): the B lowest-rc routes. Hard forward (the actual top-B routes
    from the pool), soft backward (a route-pool softmax excluding previously selected routes).

    ``gumbel`` turns the deterministic top-B into a **Gumbel top-k SAMPLE**: standard-Gumbel noise
    is added to ``z`` before both the hard argmax-top-B AND the backward softmax (same perturbed
    logits, so the straight-through estimator stays consistent). This stochastic re-selection
    explores the (multi-dual) route pool instead of overfitting one deterministic top-B, and gives
    a lower-bias ST gradient. ``q``'s gradient still flows through ``z``'s numerator (noise is
    detached)."""
    M = A_pool.shape[0]
    zsel = z + _gumbel_like(z) if gumbel else z
    hard = torch.topk(zsel.detach(), B).indices.tolist()
    used_idx = []                                          # python list -> fresh mask each step
    a_list, c_list, w_list = [], [], []
    for b in range(B):
        mask = torch.zeros(M, dtype=torch.bool, device=z.device)   # fresh (avoid in-place version bump)
        if used_idx:
            mask[used_idx] = True
        w = torch.softmax(zsel.masked_fill(mask, _NEG), dim=0)
        a_soft = w @ A_pool
        c_soft = w @ c_pool
        idx = hard[b]
        if forward == "st_hard":
            a_out = A_pool[idx].detach() + a_soft - a_soft.detach()
            c_out = c_pool[idx].detach() + c_soft - c_soft.detach()
        else:
            a_out, c_out = a_soft, c_soft
        a_list.append(a_out)
        c_list.append(c_out)
        w_list.append(w)
        used_idx.append(idx)
    return a_list, c_list, {"w": w_list, "hard_idx": hard}


def _select_part2_diverse(z, A_pool, c_pool, B, gamma_div, forward, gumbel=False):
    """part2_diverse (soft_light.md Part F): B non-redundant routes via a sequential coverage
    discount with hard greedy coverage update.

    The penalty is SCALE-INVARIANT: ``penalty = gamma_div * z_scale * (A_pool @ covered)`` where
    ``z_scale = std(z)`` is the spread of the route logits. Without the ``z_scale`` factor a fixed
    ``gamma_div`` behaves wildly differently across instance sizes -- ``z = -(rc/scale)/tau_route``
    is O(10^2) at n=35 but O(10^4) at X-set, so an unscaled penalty (O(gamma_div * coverage_count))
    is meaningful at small n yet negligible at large n (needs gamma_div~100 to bite). Normalizing by
    ``z_scale`` makes ``gamma_div`` a dimensionless dial (~"z-stds of discount per already-covered
    customer") that transfers across scales, like ``eta`` in :func:`soft_batch`."""
    M, n = A_pool.shape
    z_scale = z.detach().std().clamp(min=1e-9) if M > 1 else torch.ones((), dtype=z.dtype, device=z.device)
    z = z + _gumbel_like(z) if gumbel else z               # Gumbel top-k sample (noise fixed across B steps)
    used_idx = []                                          # python list -> fresh mask each step
    covered = torch.zeros(n, dtype=A_pool.dtype, device=z.device)
    a_list, c_list, w_list, hard = [], [], [], []
    for b in range(B):
        mask = torch.zeros(M, dtype=torch.bool, device=z.device)    # fresh (avoid in-place version bump)
        if used_idx:
            mask[used_idx] = True
        zb = (z - gamma_div * z_scale * (A_pool @ covered)).masked_fill(mask, _NEG)
        w = torch.softmax(zb, dim=0)
        a_soft = w @ A_pool
        c_soft = w @ c_pool
        idx = int(torch.argmax(zb.detach()))
        if forward == "st_hard":
            a_out = A_pool[idx].detach() + a_soft - a_soft.detach()
            c_out = c_pool[idx].detach() + c_soft - c_soft.detach()
        else:
            a_out, c_out = a_soft, c_soft
        a_list.append(a_out)
        c_list.append(c_out)
        w_list.append(w)
        hard.append(idx)
        covered = covered + A_pool[idx].detach()           # hard greedy coverage (st_hard default)
        used_idx.append(idx)
    return a_list, c_list, {"w": w_list, "hard_idx": hard}


def _route_entropy(w_list):
    """Sum of Shannon entropies of the per-column route-selection distributions (differentiable in
    q via z). The soft-LIGHT analogue of the Bellman pricer's transition entropy (MaxEnt term)."""
    ent = None
    for w in w_list:
        # NaN-safe x*log(x): masked routes (_NEG) and softmax underflow give w==0 exactly. The
        # torch.where(w>0, w*log(w), 0) form is correct in the FORWARD but NaN in the BACKWARD --
        # the unselected branch w*log(w) is still evaluated for w==0, and d/dw[w log w]=log w+1=-inf
        # there, so where() routes 0*(-inf)=NaN into the gradient. clamp_min keeps log finite; for
        # w==0 the forward term 0*log(eps)=0 is unchanged and the grad flows back through softmax as
        # ~0 (the softmax Jacobian carries a w factor), so the entropy value/gradient are preserved.
        h = -(w * torch.log(w.clamp_min(1e-30))).sum()
        ent = h if ent is None else ent + h
    return ent


def _batch_diversity(A_sel):
    """Pairwise customer overlap diagnostics for the selected hard batch (A_sel: (B,n) 0/1)."""
    B = A_sel.shape[0]
    if B < 2:
        return 0.0, 0.0, 0
    inter = A_sel @ A_sel.t()                              # (B,B) |i & j|
    sz = A_sel.sum(1)                                      # |i|
    union = sz.view(-1, 1) + sz.view(1, -1) - inter
    jacc = inter / union.clamp(min=1.0)
    denom = (sz.view(-1, 1) * sz.view(1, -1)).clamp(min=1.0).sqrt()
    cos = inter / denom
    iu = torch.triu_indices(B, B, offset=1, device=A_sel.device)
    pj = jacc[iu[0], iu[1]]
    pc = cos[iu[0], iu[1]]
    dup = int((pj >= 1.0 - 1e-9).sum())
    return float(pj.mean()), float(pc.mean()), dup


def soft_price_pool_replay(q, A_pool, c_pool, *, out_cols=30, tau=0.2, tau_route=None,
                           batch_mode="top_b", gamma_div=0.5, forward="st_hard", scale=None,
                           lambda_dual=None, select_mode="det", pdual_sigma=0.1,
                           return_entropy=False, return_stats=False, dtype=torch.float64):
    """Score a FIXED, pre-generated route pool at ``q`` and emit ``B`` straight-through columns.

    Identical to :func:`soft_price_light_beam` from the ``rc = c_pool - A_pool @ q`` line onward --
    only the pool's origin differs. There the pool comes from the differentiable beam (a surrogate
    for LIGHT); here it is the REAL candidate pool RouteOpt's ng-route LIGHT pricer produced at this
    state, harvested offline. That is the whole point of this backend: the pricer never has to be
    differentiable or even re-implemented, it only has to hand over a pool once, so train and deploy
    run against the SAME pricer and the surrogate cannot drift from the solver's route set.

    What it approximates: deployment prices LIGHT AT ``q`` and takes the routes the labeling finds
    there. Training cannot re-run the labeling per gradient step, so it re-ranks a LARGER pool
    generated at ``lambda`` by ``rc(q)`` and takes the top-B. The two coincide only insofar as the
    lambda-pool contains what a q-pricer would have found, which is why the pool is harvested with
    ``NCP_LIGHT_COL_UB`` well above the deployed add count.

    ``A_pool`` (M, n) carries ng-route MULTIPLICITY (a customer visited twice has coefficient 2),
    matching the master's own coefficients. Gradient path is exactly as in the beam backend: q is
    attached only through ``rc``, the pool is a constant.
    """
    if batch_mode not in ("top_b", "part2_diverse"):
        raise ValueError(f"unknown batch_mode {batch_mode!r}")
    if forward not in ("st_hard", "pure_soft"):
        raise ValueError(f"unknown forward {forward!r}")
    if select_mode not in ("det", "gumbel", "pdual"):
        raise ValueError(f"unknown select_mode {select_mode!r}")

    q = q.to(dtype)
    device = q.device
    A_pool = torch.as_tensor(A_pool, dtype=dtype, device=device)
    c_pool = torch.as_tensor(c_pool, dtype=dtype, device=device)
    if A_pool.shape[0] == 0:
        raise RuntimeError("soft_price_pool_replay: empty candidate pool for this state")
    # `scale` normalizes rc into the same units the beam backend uses so that `tau_route` keeps its
    # calibrated meaning; _route_logits then divides by rc's own detached spread anyway, so the
    # exact value only has to be positive and stable across states.
    scale_f = float(scale) if scale is not None else 1.0
    tau_r = float(tau if tau_route is None else tau_route)

    rc = c_pool - A_pool @ q
    if select_mode == "pdual":
        spread = q.detach().std().clamp(min=1e-9)
        eps = (float(pdual_sigma) * spread * torch.randn_like(q)).detach()
        z = _route_logits(c_pool - A_pool @ (q + eps), scale_f, tau_r)
    else:
        z = _route_logits(rc, scale_f, tau_r)
    B = min(int(out_cols), A_pool.shape[0])
    gumbel = (select_mode == "gumbel")
    if batch_mode == "top_b":
        a_list, c_list, sel = _select_top_b(z, A_pool, c_pool, B, forward, gumbel=gumbel)
    else:
        a_list, c_list, sel = _select_part2_diverse(z, A_pool, c_pool, B, float(gamma_div),
                                                    forward, gumbel=gumbel)

    out = (a_list, c_list)
    if return_entropy:
        out = out + (_route_entropy(sel["w"]),)
    if return_stats:
        with torch.no_grad():
            hidx = sel["hard_idx"]
            A_sel = A_pool[hidx]
            avg_overlap, avg_cos, dup = _batch_diversity(A_sel)
            # Selection-temperature diagnostics. The ST estimator is only meaningful while the
            # backward softmax is neither uniform (huge bias: a_soft is a pool average, nothing
            # like the hard route used in the forward) nor one-hot (no gradient reaches q). Both
            # failure modes are invisible in the loss, so surface them: `eff_support` is the
            # perplexity exp(H) of the FIRST selection softmax (1 = one-hot, M = uniform) and
            # `st_gap` is the relative distance between the soft surrogate and its hard route.
            w0 = sel["w"][0]
            p = w0.clamp_min(1e-30)
            eff_support = float(torch.exp(-(p * p.log()).sum()))
            a_soft0 = w0 @ A_pool
            a_hard0 = A_pool[hidx[0]]
            st_gap = float((a_soft0 - a_hard0).norm() / a_hard0.norm().clamp_min(1e-9))
            stats = {"backend": "light_pool_replay", "batch_mode": batch_mode, "forward": forward,
                     "select_mode": select_mode, "pdual_sigma": float(pdual_sigma),
                     "out_cols": B, "num_pool": int(A_pool.shape[0]),
                     "tau_route": tau_r, "gamma_div": float(gamma_div),
                     "eff_support": eff_support, "st_gap": st_gap,
                     "batch_coverage": int((A_sel.sum(0) > 0).sum()),
                     "avg_pair_overlap": avg_overlap, "avg_pair_cosine": avg_cos,
                     "dup_routes": dup, "rc_q_min": float(rc[hidx].min()),
                     "rc_q_mean": float(rc[hidx].mean()), "hard_idx": [int(i) for i in hidx]}
            if lambda_dual is not None:
                lam = torch.as_tensor(lambda_dual, dtype=dtype, device=device)
                rc_lam = (c_pool - A_pool @ lam)[hidx]
                stats["rc_lambda_min"] = float(rc_lam.min())
                stats["rc_lambda_mean"] = float(rc_lam.mean())
                # Share of the selected batch that would survive a keep-by-rc(lambda) filter.
                # Deployment keeps by rc(q), so this is a diagnostic, not a constraint: a guide
                # whose picks are ALL improving at lambda is not looking ahead at all.
                stats["addable_rate_lambda"] = float((rc_lam < -1e-5).double().mean())
        out = out + (stats,)
    return out


def soft_price_light_beam(q, dist_pad, demand, capacity, tau, *, beam_width=16,
                          route_pool_size=128, out_cols=4, batch_mode="top_b",
                          prune_op="st_topk", tau_route=None, gamma_div=0.5,
                          lambda_dual=None, keep_dual_mode="q", forward="st_hard",
                          graph_mode="dense", knn=None, graph=None,
                          empty_fallback="strict", maxlen=None, scale=None,
                          dual_bank=None, select_mode="det", pdual_sigma=0.1,
                          return_entropy=False, return_stats=False, dtype=torch.float64):
    """Soft LIGHT beam pricer (soft_light.md Parts A-G).

    Returns a LIST of ``B = min(out_cols, |pool|)`` soft columns:
    ``(a_list, c_list)`` (+ summed entropy if ``return_entropy``) (+ a detached stats dict if
    ``return_stats``). Each ``a_list[b]`` is ``(n,)`` (customer incidence, 0/1 in forward under
    ``st_hard``) and ``c_list[b]`` is the scalar TRUE route cost -- both differentiable in ``q``.

    ``dual_bank`` (optional): a list of EXTRA detached duals ``(n,)`` (e.g. the min-norm anchor
    ``lam0`` and/or face-spanning duals). The route pool is built by unioning the beams at ``q``
    AND every bank dual, so the candidate set is robust to which vertex of the degenerate
    optimal-dual face is priced. Routes are always re-scored at the LIVE ``q`` (the gradient path
    is unchanged -- the bank only enlarges the constant candidate set).

    ``select_mode``: ``"det"`` (deterministic top-B, the original), ``"gumbel"`` (Gumbel top-k
    SAMPLE -- independent noise added to each route LOGIT; ``tau_route`` is the exploration
    temperature), or ``"pdual"`` (perturbed-DUAL top-B -- Gaussian noise ``eps`` added to the DUAL
    ``q`` itself, scaled by ``pdual_sigma * std(q)``, then ALL routes re-scored at ``q+eps`` and the
    deterministic top-B taken). ``pdual`` differs from ``gumbel`` in WHERE the noise lives: on the
    n-dim dual (so it propagates through ``A_pool`` -> routes sharing customers get CORRELATED score
    shifts, a structured perturb-and-MAP) vs. on the M independent route logits. ``eps`` is detached,
    so ``q``'s gradient path is unchanged (it is a constant per-route offset on the reduced cost)."""
    if prune_op != "st_topk":
        raise NotImplementedError(f"prune_op={prune_op!r}; only 'st_topk' is implemented")
    if batch_mode not in ("top_b", "part2_diverse"):
        raise ValueError(f"unknown batch_mode {batch_mode!r}")
    if forward not in ("st_hard", "pure_soft"):
        raise ValueError(f"unknown forward {forward!r}")
    if select_mode not in ("det", "gumbel", "pdual"):
        raise ValueError(f"unknown select_mode {select_mode!r}")

    q = q.to(dtype)
    device = q.device
    n = int(q.shape[0])
    dpad = dist_pad.to(device=device, dtype=torch.float64)
    S = n + 1
    dist_uv = dpad[0:n + 1, 1:n + 1]                       # (n+1, n) TRUE distance (node -> customer)
    dist_to_sink = dpad[0:n + 1, S]                        # (n+1,)   TRUE distance (node -> depot)
    if scale is None:
        scale = dpad[dpad > 0].mean()
    scale_f = float(scale)
    tau_r = float(tau if tau_route is None else tau_route)

    # ---- detached numpy views for the beam (score = NORMALIZED, cost = TRUE) ----
    # qn_list = q (the live query) UNIONED with every extra bank dual (min-norm anchor / face
    # duals), each normalized by the same instance scale. Single dual -> the original LIGHT beam.
    qn = (q.detach().to(torch.float64) / scale_f).cpu().numpy()
    qn_list = [qn]
    if dual_bank is not None:
        for d in dual_bank:
            dt = d.detach() if torch.is_tensor(d) else torch.as_tensor(d)
            qn_list.append((dt.to(torch.float64).reshape(-1) / scale_f).cpu().numpy())
    duv = (dist_uv / scale_f).cpu().numpy()
    dsink = (dist_to_sink / scale_f).cpu().numpy()
    d_true = dist_uv.cpu().numpy()
    dsink_true = dist_to_sink.cpu().numpy()
    dem_np = (demand.detach().cpu().numpy() if torch.is_tensor(demand) else np.asarray(demand))
    dem = np.maximum(np.round(dem_np).astype(np.int64), 1)   # true integer demands (>=1)
    Q = int(round(float(capacity)))                          # TRUE capacity (no q_cap scaling)

    succ = build_light_graph(d_true, dem, Q, n, graph_mode, knn=knn, graph=graph)
    with torch.no_grad():
        A_np, c_np, seqs, counts = _run_light_beam(
            qn_list, duv, dsink, d_true, dsink_true, dem, Q, n, succ,
            int(beam_width), int(route_pool_size), maxlen)

    # ---- empty route pool ----
    if A_np is None:
        if empty_fallback == "chunked":
            from .soft_pricer import soft_price_elem
            a_hat, c_hat = soft_price_elem(q, dist_pad, demand, capacity, tau,
                                           pricer_backend="chunked_elementary", dtype=dtype)
            out = ([a_hat], [c_hat])
            if return_entropy:
                out = out + (torch.zeros((), dtype=dtype, device=device),)
            if return_stats:
                out = out + ({"backend": "soft_light_beam", "empty_fallback": True,
                              "out_cols": 1, **counts},)
            return out
        raise RuntimeError(
            "soft_light_beam: empty route pool (no feasible route under current q) -- "
            "pass empty_fallback='chunked' to fall back, or check graph_mode / capacity")

    A_pool = torch.as_tensor(A_np, dtype=dtype, device=device)
    c_pool = torch.as_tensor(c_np, dtype=dtype, device=device)

    # ---- differentiable route logits (q ATTACHED; A_pool / c_pool constant) ----
    rc = c_pool - A_pool @ q                               # (M,) TRUE reduced cost at the live q (stats)
    if select_mode == "pdual":
        # perturbed-DUAL re-selection: perturb the dual q -> q+eps (eps detached, Gaussian scaled by
        # the dual's own spread so pdual_sigma is dimensionless), re-score ALL routes at the perturbed
        # dual, then take the deterministic top-B. The perturbation propagates through A_pool, so
        # routes sharing customers get CORRELATED score shifts (a structured perturb-and-MAP on the
        # dual, unlike Gumbel's independent per-logit noise). q's gradient path is UNCHANGED: eps is a
        # constant per-route offset, so d(rc_sel)/dq == d(rc)/dq -- only WHICH routes win changes.
        spread = q.detach().std().clamp(min=1e-9)
        eps = (float(pdual_sigma) * spread * torch.randn_like(q)).detach()
        rc_sel = c_pool - A_pool @ (q + eps)
        z = _route_logits(rc_sel, scale_f, tau_r)
    else:
        z = _route_logits(rc, scale_f, tau_r)              # scale-invariant; higher z = lower rc
    B = min(int(out_cols), A_pool.shape[0])
    gumbel = (select_mode == "gumbel")
    if batch_mode == "top_b":
        a_list, c_list, sel = _select_top_b(z, A_pool, c_pool, B, forward, gumbel=gumbel)
    else:
        a_list, c_list, sel = _select_part2_diverse(z, A_pool, c_pool, B, float(gamma_div),
                                                    forward, gumbel=gumbel)

    out = (a_list, c_list)
    if return_entropy:
        out = out + (_route_entropy(sel["w"]),)
    if return_stats:
        with torch.no_grad():
            hidx = sel["hard_idx"]
            A_sel = A_pool[hidx]
            rc_sel = rc[hidx]
            avg_overlap, avg_cos, dup = _batch_diversity(A_sel)
            stats = {"backend": "soft_light_beam", "batch_mode": batch_mode, "forward": forward,
                     "select_mode": select_mode, "num_duals": len(qn_list),
                     "pdual_sigma": float(pdual_sigma),
                     "out_cols": B, "beam_width": int(beam_width),
                     "route_pool_size": int(route_pool_size), "graph_mode": graph_mode,
                     "tau_route": tau_r, "gamma_div": float(gamma_div), "empty_fallback": False,
                     "num_expanded": counts["num_expanded"], "num_kept": counts["num_kept"],
                     "num_emitted": counts["num_emitted"], "num_pool": counts["num_pool"],
                     "batch_coverage": int((A_sel.sum(0) > 0).sum()),
                     "avg_pair_overlap": avg_overlap, "avg_pair_cosine": avg_cos,
                     "dup_routes": dup, "rc_q_min": float(rc_sel.min()),
                     "rc_q_mean": float(rc_sel.mean()), "hard_idx": [int(i) for i in hidx]}
            if lambda_dual is not None:
                lam = torch.as_tensor(lambda_dual, dtype=dtype, device=device)
                rc_lam = (c_pool - A_pool @ lam)[hidx]
                stats["rc_lambda_min"] = float(rc_lam.min())
                stats["rc_lambda_mean"] = float(rc_lam.mean())
                stats["addable_rate_lambda"] = float((rc_lam < -1e-5).double().mean())
        out = out + (stats,)
    return out
