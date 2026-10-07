"""Component A (Route C): differentiable soft resource-extended pricer.

A smooth, autograd-friendly stand-in for the exact ESPPRC pricer, used ONLY at training
time (unsupervised_learning.md Sec 2). It is never used at deployment -- approximate
feasibility is therefore harmless, it only carries a gradient.

State is ``(node u, cumulative load b)``. Because customer demands are positive integers,
every customer transition raises ``b`` by ``d_v >= 1``, so the soft-Bellman state graph is
a DAG ordered by load: the value function is the EXACT fixed point of a single backward
sweep over ``b = Q .. 0`` (no fixed-point iteration / no damping). A forward sweep over the
converged soft policy returns the soft column as expected usage:

  * per-customer coverage ``a_hat`` (the soft incidence vector), clamped to [0, 1];
  * the expected (true) arc cost ``c_hat``.

Both are differentiable in the corrected dual ``q`` (hence in the GNN parameters).

Node space matches the solver's padded pricing graph (cvrp_cg/solver.py): index 0 = origin
(depot start), 1..n = customers, n+1 = sink (depot end). The arc reward mirrors the exact
pricer (julia_src/espprc.jl): visiting customer v earns its dual q_v, so arc (u, v) costs
``dist[u, v] - q_v``; capacity lives in the state (load), never in the dual.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as _ckpt

# Mask value for infeasible / forbidden transitions. Finite (not -inf) to avoid NaNs in
# logsumexp/softmax gradients; exp(-1e30) is exactly 0 so these entries are inert.
NEG = -1e30


def _resolve_chunked(pricer_backend, dense_impl, chunk_size, n):
    """Whether the elementary forward runs the chunked-over-destination rollout.

    Shared by :func:`soft_price_elem`'s dispatch and ``unsupervised._price_ckpt``'s outer-checkpoint
    guard so the two never disagree (a mismatch would re-introduce the nested-checkpoint penalty).
    ``dense_impl="auto"`` (the default) chunks only when the rollout splits into >1 chunk
    (``n > chunk_size``) -- at one chunk the chunked path equals the full tensor with no memory
    benefit, so small instances (e.g. n=35 < 128) stay on the faster full path."""
    if pricer_backend == "chunked_elementary":
        return True
    if pricer_backend == "elementary_rollout":
        return dense_impl == "chunked" or (dense_impl == "auto" and n > int(chunk_size))
    return False


def pad_distance(distance) -> torch.Tensor:
    """``(n+1, n+1)`` physical distance -> ``(n+2, n+2)`` padded pricing distance.

    Origin = node 0, customers 1..n, sink = node n+1. The sink is a duplicate of the depot
    (node 0): arcs into the sink cost the customer->depot distance, matching the solver's
    padding (cvrp_cg/solver.py). Arcs *out of* the sink and *into* the origin are never used.
    """
    d = np.asarray(distance, dtype=np.float64)
    m = d.shape[0]                       # n + 1
    n = m - 1
    pad = np.zeros((n + 2, n + 2), dtype=np.float64)
    pad[:m, :m] = d                      # nodes 0..n
    pad[:m, n + 1] = d[:, 0]             # arc u -> sink  ==  arc u -> depot
    pad[n + 1, :m] = d[0, :]            # (unused) arc sink -> *
    return torch.from_numpy(pad)


def soft_price(q, dist_pad, demand, capacity, tau, clamp: bool = True):
    """Soft pricer. Returns ``(a_hat (n,), c_hat scalar)``, differentiable in ``q``.

    q        : (n,)        corrected dual over customers (cast to float64 internally).
    dist_pad : (n+2, n+2)  padded distance from :func:`pad_distance` (constant).
    demand   : (n,)        positive-integer customer demands (constant).
    capacity : scalar Q.
    tau      : softening temperature (> 0); anneal high -> low over training.
    clamp    : clamp ``a_hat`` to <= 1 (it is an expected visit count). False exposes the
               raw count (used by the unit test to confirm the clamp engages).
    """
    dtype = torch.float64
    q = q.to(dtype)
    device = q.device                                       # run on q's device (GPU-capable)
    dist_pad = dist_pad.to(device=device, dtype=dtype)
    n = int(q.shape[0])
    Q = int(round(float(capacity)))
    dem = torch.as_tensor(demand, device=device).round().long()   # (n,)
    S = n + 1                                               # sink node index

    dist_uv = dist_pad[0:n + 1, 1:n + 1]                    # (n+1, n) arc u -> customer (col j = node j+1)
    dist_to_sink = dist_pad[0:n + 1, S]                     # (n+1,)   arc u -> sink

    # self-loop mask: row u in 0..n, col j in 0..n-1 (customer node j+1); forbid u == j+1.
    u_idx = torch.arange(n + 1, device=device).view(-1, 1)
    self_mask = (u_idx == torch.arange(1, n + 1, device=device).view(1, -1))   # (n+1, n)
    cust_nodes = torch.arange(1, n + 1, device=device)     # customer node indices

    # ---- backward value sweep: b = Q .. 0 (exact; DAG ordered by load) ----
    # V[u, b] ~= soft-min reduced-cost-to-go from (u, b) to the sink. V[sink, :] = 0.
    V = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
    P_by_b = [None] * (Q + 1)
    rows = torch.arange(n + 1, device=device)
    for b in range(Q, -1, -1):
        tgt = b + dem                                       # (n,) target load on visiting each customer
        feas = tgt <= Q
        tgt_c = torch.clamp(tgt, max=Q)
        Vnext = V[cust_nodes, tgt_c]                        # (n,) V at (v, b + d_v)
        # logits of arc (u -> customer j):  (-(dist - q_v) - V_next) / tau
        M = (-dist_uv + q.view(1, -1) - Vnext.view(1, -1)) / tau     # (n+1, n)
        M = M.masked_fill(~feas.view(1, -1), NEG)          # capacity-infeasible successors
        M = M.masked_fill(self_mask, NEG)                  # no immediate self-loop
        s = (-dist_to_sink / tau).view(-1, 1)              # (n+1, 1) arc (u -> sink), always feasible
        logits = torch.cat([M, s], dim=1)                  # (n+1, n+1): n customers + sink
        Vb = -tau * torch.logsumexp(logits, dim=1)         # (n+1,)
        cols = torch.full((n + 1,), b, dtype=torch.long, device=device)
        V = V.index_put((rows, cols), Vb, accumulate=True)
        P_by_b[b] = torch.softmax(logits, dim=1)           # (n+1, n+1) soft transition law at load b

    # ---- forward flow sweep: b = 0 .. Q ----
    # Fin[u, b] = expected mass arriving at state (u, b). Mass starts at (origin, 0) and
    # leaks to the sink; each (customer, load) is written exactly once (b = load - d_v).
    Fin = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
    Fin = Fin.index_put((torch.tensor([0], device=device), torch.tensor([0], device=device)),
                        torch.ones(1, dtype=dtype, device=device))
    c_hat = torch.zeros((), dtype=dtype, device=device)
    for b in range(0, Q + 1):
        Pb = P_by_b[b]                                      # (n+1, n+1)
        m = Fin[0:n + 1, b]                                 # (n+1,) mass at (u, b)
        # expected outgoing arc cost (true distance), customers + sink
        dcost = (Pb[:, 0:n] * dist_uv).sum(1) + Pb[:, n] * dist_to_sink   # (n+1,)
        c_hat = c_hat + (m * dcost).sum()
        # customer inflow contributions: contrib[j] = sum_u m[u] * P(u -> j)
        contrib = m @ Pb[:, 0:n]                            # (n,)
        tgt = b + dem
        feas = tgt <= Q
        if bool(feas.any()):
            incr = torch.zeros_like(Fin)
            incr = incr.index_put((cust_nodes[feas], tgt[feas]), contrib[feas], accumulate=True)
            Fin = Fin + incr

    a_hat = Fin[1:n + 1, :].sum(1)                          # (n,) expected visits per customer
    if clamp:
        a_hat = a_hat.clamp(max=1.0)                        # it is a visit count; clamp (don't renormalize)
    return a_hat, c_hat


def soft_price_elem(q, dist_pad, demand, capacity, tau, maxlen=None, q_cap=256, maxlen_cap=48,
                    return_entropy=False, dtype=torch.float64, topk=None,
                    pricer_backend="elementary_rollout", dense_impl="auto",
                    chunk_size=128, chunk_checkpoint=True, return_stats=False, light_opts=None):
    """Elementary soft pricer: returns ``(a_hat (n,), c_hat scalar)``, differentiable in ``q``.

    ``pricer_backend`` selects the rollout implementation (both give the SAME elementary column):
      * ``"elementary_rollout"`` (default): ``dense_impl`` chooses the implementation -- ``"auto"``
        (default) runs the lossless chunked-over-destination rollout when it helps
        (``n > chunk_size``, i.e. >1 chunk -> real memory benefit) and the reference full dense
        rollout otherwise; ``"chunked"`` / ``"full"`` force one or the other. The chunked rollout
        never builds the ``(n+1, Q+1, n)`` tensor and matches full up to fp reassociation (lossless:
        f64 grad cosine 1.0, peak GPU mem ~16-20x lower at X-set scale -- soft_pricer_chunked.md).
      * ``"chunked_elementary"``: forces the chunked rollout (``dense_impl`` ignored).
    ``chunk_size`` / ``chunk_checkpoint`` control the chunked destination loop (each chunk body is
    gradient-checkpointed under grad so the ``(n+1, Q+1, w)`` intermediates are recomputed in
    backward; 128 is the measured X-set speed sweet spot). At n=35 (< chunk_size) ``auto`` keeps the
    full path, so small-n behavior is byte-identical to before.

    Fixes the non-elementarity of :func:`soft_price` (which, at realistic dual scales, finds
    degenerate routes that revisit high-dual customers to re-earn their duals). Two passes:

      * BACKWARD: the (node, load) soft value ``V`` (the same DP as :func:`soft_price`), used
        only as an optimistic cost-to-go GUIDE -- it provides the lookahead that a myopic
        forward construction lacks (improving routes are multi-customer; no single insertion
        helps once the singletons are LP-optimal).
      * FORWARD: an ELEMENTARY soft rollout. It maintains a soft ``vis`` (expected coverage)
        and gates the per-step policy by ``log(1 - vis)`` so already-(softly-)visited
        customers are not revisited -- removing the dual re-earning. The policy scores
        ``-(dist[u,v] - q_v) - V[v, b+d_v]`` (guided), masked by capacity and ``vis``.

    ``maxlen`` caps the number of route positions (default Q; routes terminate early when mass
    reaches the sink). The visited gate is a GLOBAL (marginal-coverage) approximation of
    per-path elementarity -- exact as tau -> 0 (mass concentrates on one path), approximate at
    high tau (fine for a training surrogate).

    ``dtype`` controls the rollout precision. Default float64; pass torch.float32 for a large GPU
    speedup on consumer cards (RTX 5090 fp64 matmul is ~38x slower than fp32) -- the soft pricer
    is only a training surrogate, so fp32's ~1e-3 relative error is harmless (it just carries a
    gradient; exactness is restored by ESPPRC at deploy).
    """
    if pricer_backend not in ("elementary_rollout", "chunked_elementary", "soft_light_beam"):
        raise ValueError(f"unknown pricer_backend {pricer_backend!r}")
    q = q.to(dtype)
    device = q.device                                       # run on q's device (GPU-capable)
    dist_pad = dist_pad.to(device=device, dtype=dtype)
    n = int(q.shape[0])
    Q = int(round(float(capacity)))
    dem = torch.as_tensor(demand, device=device).round().long()   # (n,)
    if topk is not None and int(topk) < n and pricer_backend != "elementary_rollout":
        # Top-K is the sparse elementary rollout; the chunked backend uses dense chunked destination
        # loops -- the two are mutually exclusive.
        raise NotImplementedError("Top-K is only supported with pricer_backend='elementary_rollout'")
    # Capacity scaling: the soft-Bellman is O(n^2 * Q) memory/time -- high-capacity instances
    # (X-set Q up to ~780) OOM the GPU. Scale demand+capacity by an integer factor f so Q<=q_cap,
    # preserving customers-per-route (Q / mean_demand, the CG-relevant ratio). Demands floor at 1
    # (no free customers). Only the pricer's route feasibility is scaled; the returned coverage
    # a_hat (n,) and cost c_hat (true distance) are unchanged in meaning.
    # q_cap=256 (was 128): the scaling is LOSSY -- rounding demands to fewer levels distorts which
    # customers co-fit in a route, hence a_hat/gradient. Measured: q_cap=128 vs the true Q on a
    # Q=218 instance gave a-relerr 1.13 / grad-cos 0.12 (signal badly degraded). 256 roughly halves
    # that distortion on large-Q instances; the extra Q dimension is paid for by fp32 (half memory)
    # + adaptive checkpointing. Going LOWER (64/32) destroys the gradient (grad-cos ~0) -- do not.
    if q_cap is not None and Q > q_cap:
        f = (Q + q_cap - 1) // q_cap
        Q = max(1, Q // f)
        dem = torch.clamp(torch.div(dem.double(), f).round().long(), min=1)
    S = n + 1

    dist_uv = dist_pad[0:n + 1, 1:n + 1]                    # (n+1, n) TRUE distance (for cost)
    dist_to_sink = dist_pad[0:n + 1, S]                     # (n+1,)   TRUE distance (for cost)
    # tau acts on SCALE-NORMALIZED reduced costs so it is a meaningful temperature regardless
    # of instance scale (raw reduced costs are ~hundreds here; an unscaled tau would be ~0,
    # saturating the policy and killing the coverage gradient).
    scale = dist_pad[dist_pad > 0].mean()

    if pricer_backend == "soft_light_beam":
        # Soft LIGHT label-beam surrogate (soft_light.md): approximates RouteOpt's LIGHT heuristic
        # (NOT the EXACT Bellman pricers above). Uses the NORMALIZED scores via `scale` but the TRUE
        # demand/capacity (it ignores q_cap). Returns a LIST of soft columns, configured via the
        # `light_opts` dict. Local import avoids a module-load cycle.
        from .soft_light import soft_price_light_beam
        return soft_price_light_beam(q, dist_pad, demand, capacity, tau, scale=scale,
                                     return_entropy=return_entropy, return_stats=return_stats,
                                     dtype=dtype, **(light_opts or {}))

    duv = dist_uv / scale                                   # normalized (for the policy/value)
    dsink = dist_to_sink / scale
    qn = q / scale
    cust_nodes = torch.arange(1, n + 1, device=device)
    self_mask = (torch.arange(n + 1, device=device).view(-1, 1)
                 == torch.arange(1, n + 1, device=device).view(1, -1))

    if topk is not None and int(topk) < n:
        # Top-K sparse rollout: each node u only transitions to its K nearest customers, so the
        # per-step policy tensor is (n+1, Q+1, K) instead of (n+1, Q+1, n) -- O(n*K*Q) not
        # O(n^2*Q) memory/time. Routing is local (far customers have huge dist-q -> ~0 softmax
        # mass), so this is near-lossless and mirrors the deployment kNN graph. The Fin scatter
        # tail back into customer space is identical to the dense path.
        K = int(topk)
        # Select top-K by REDUCED COST (dist - q), not raw distance: a high-dual customer is
        # attractive to price even when far (the policy logit is -(dist-q)-V). Pure-distance
        # top-K drops those and badly distorts the soft column.
        big = (duv - qn.view(1, -1)).masked_fill(self_mask, 1e30)   # (n+1, n) reduced cost, self excl
        nbr = big.topk(K, dim=1, largest=False).indices    # (n+1, K) lowest-reduced-cost customers
        nbr_node = nbr + 1                                  # (n+1, K) node idx 1..n
        duv_k = torch.gather(duv, 1, nbr)                  # (n+1, K) normalized (policy/value)
        dist_k = torch.gather(dist_uv, 1, nbr)            # (n+1, K) TRUE distance (cost)
        qn_k = qn[nbr]                                      # (n+1, K)
        dem_k = dem[nbr]                                    # (n+1, K) long
        ml = (Q if maxlen is None else maxlen)
        if maxlen_cap is not None:
            ml = min(ml, maxlen_cap)
        # ---- backward value V over load (top-K) ----
        V = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
        rows = torch.arange(n + 1, device=device)
        for b in range(Q, -1, -1):
            tgt = b + dem_k                                # (n+1, K)
            feas = tgt <= Q
            Vnext = V[nbr_node, torch.clamp(tgt, max=Q)]   # (n+1, K)
            M = ((-duv_k + qn_k - Vnext) / tau).masked_fill(~feas, NEG)
            s = (-dsink / tau).view(-1, 1)
            Vb = -tau * torch.logsumexp(torch.cat([M, s], dim=1), dim=1)
            V = V.index_put((rows, torch.full((n + 1,), b, dtype=torch.long, device=device)), Vb, accumulate=True)
        # precompute B_term guide (n+1, Q+1, K) and feasibility
        b_ar = torch.arange(Q + 1, device=device).view(1, Q + 1, 1)
        tgt_bk = b_ar + dem_k.view(n + 1, 1, K)            # (n+1, Q+1, K)
        feas_bk = tgt_bk <= Q
        Vnext_bk = V[nbr_node.view(n + 1, 1, K).expand(n + 1, Q + 1, K), torch.clamp(tgt_bk, max=Q)]
        A_term_k = (-duv_k + qn_k) / tau                   # (n+1, K)
        B_term_k = (-Vnext_bk) / tau                       # (n+1, Q+1, K)
        s_logit = (-dsink / tau)                           # (n+1,)
        # feasible (load, customer) pairs for the Fin scatter (global customer space, same as dense)
        feas_g = (torch.arange(Q + 1, device=device).view(-1, 1) + dem.view(1, -1)) <= Q   # (Q+1, n)
        bb, jj = torch.where(feas_g)
        tgt_node = jj + 1
        tgt_load = bb + dem[jj]
        # ---- forward rollout (top-K) ----
        Fin = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
        Fin = Fin.index_put((torch.tensor([0], device=device), torch.tensor([0], device=device)),
                            torch.ones(1, dtype=dtype, device=device))
        vis = torch.zeros(n, dtype=dtype, device=device)
        c_hat = torch.zeros((), dtype=dtype, device=device)
        ent = torch.zeros((), dtype=dtype, device=device)
        nbr_flat = nbr.reshape(1, -1)                      # (1, (n+1)*K) customer idx, (u,k) order
        for _step in range(ml):
            m = Fin[0:n + 1, :]                            # (n+1, Q+1)
            if float(m.sum()) < 1e-9:
                break
            gate = torch.log(torch.clamp(1.0 - vis[nbr], min=1e-6)).view(n + 1, 1, K)   # (n+1,1,K)
            logit_c = (A_term_k.view(n + 1, 1, K) + B_term_k + gate).masked_fill(~feas_bk, NEG)
            logit_s = s_logit.view(n + 1, 1, 1).expand(n + 1, Q + 1, 1)
            logits = torch.cat([logit_c, logit_s], dim=2)                           # (n+1, Q+1, K+1)
            P = torch.softmax(logits, dim=2)
            Pc, Ps = P[:, :, 0:K], P[:, :, K]
            c_hat = c_hat + torch.einsum('ub,ubk,uk->', m, Pc, dist_k) \
                          + torch.einsum('ub,ub,u->', m, Ps, dist_to_sink)
            if return_entropy:
                logZ = torch.logsumexp(logits, dim=2)
                ent = ent + (m * (logZ - (P * logits).sum(2))).sum()
            contrib = (m.unsqueeze(-1) * Pc).permute(1, 0, 2).reshape(Q + 1, (n + 1) * K)  # (Q+1,(n+1)*K)
            inflow = torch.zeros(Q + 1, n, dtype=dtype, device=device).scatter_add(
                1, nbr_flat.expand(Q + 1, -1), contrib)                            # (Q+1, n)
            vis = vis + inflow.sum(0)
            Fin = torch.zeros_like(Fin).index_put((tgt_node, tgt_load), inflow[bb, jj], accumulate=True)
        c_hat = c_hat + (Fin[0:n + 1, :].sum(1) * dist_to_sink).sum()
        if return_entropy:
            return vis.clamp(max=1.0), c_hat, ent
        return vis.clamp(max=1.0), c_hat

    # ---- backward soft value V (non-elementary guide; exact DAG sweep over load), normalized ----
    V = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
    rows = torch.arange(n + 1, device=device)
    for b in range(Q, -1, -1):
        tgt = b + dem
        feas = tgt <= Q
        Vnext = V[cust_nodes, torch.clamp(tgt, max=Q)]
        M = (-duv + qn.view(1, -1) - Vnext.view(1, -1)) / tau
        M = M.masked_fill(~feas.view(1, -1), NEG).masked_fill(self_mask, NEG)
        s = (-dsink / tau).view(-1, 1)
        Vb = -tau * torch.logsumexp(torch.cat([M, s], dim=1), dim=1)
        V = V.index_put((rows, torch.full((n + 1,), b, dtype=torch.long, device=device)), Vb, accumulate=True)

    # precompute, per (load b, customer j): guide value V[j+1, b+d_j] and capacity feasibility
    b_grid = torch.arange(Q + 1, device=device).view(-1, 1)   # (Q+1, 1)
    tgt_b = b_grid + dem.view(1, -1)                        # (Q+1, n)
    feas_b = tgt_b <= Q                                     # (Q+1, n)
    Vnext_b = V[cust_nodes.view(1, -1).expand(Q + 1, -1), torch.clamp(tgt_b, max=Q)]   # (Q+1, n)

    A_term = (-duv + qn.view(1, -1)) / tau                 # (n+1, n)  normalized -(dist-q)/tau
    B_term = (-Vnext_b) / tau                              # (Q+1, n)
    s_logit = (-dsink / tau)                               # (n+1,)
    if maxlen is None:
        maxlen = Q
    if maxlen_cap is not None:
        maxlen = min(maxlen, maxlen_cap)                   # routes visit few customers; cap steps

    # ---- forward elementary rollout: full (reference) or chunked-over-j (lossless, low memory) ----
    use_chunked = _resolve_chunked(pricer_backend, dense_impl, chunk_size, n)
    if use_chunked:
        a_hat, c_hat, ent = _forward_rollout_chunked(
            A_term, B_term, s_logit, feas_b, self_mask, dist_uv, dist_to_sink, dem, n, Q, maxlen,
            int(chunk_size), bool(chunk_checkpoint), return_entropy, dtype, device)
    else:
        a_hat, c_hat, ent = _forward_rollout_full(
            A_term, B_term, s_logit, feas_b, self_mask, dist_uv, dist_to_sink, dem, n, Q, maxlen,
            return_entropy, dtype, device)
    if return_entropy:
        return a_hat, c_hat, ent
    return a_hat, c_hat


def _forward_rollout_full(A_term, B_term, s_logit, feas_b, self_mask, dist_uv, dist_to_sink,
                          dem, n, Q, maxlen, return_entropy, dtype, device):
    """Reference dense forward elementary rollout (step-indexed; global soft-visited gate).

    Materializes the full ``(n+1, Q+1, n)`` transition tensor per step -- the O(n^2*Q) bottleneck.
    Returns ``(a_hat=vis.clamp(max=1), c_hat, ent_or_None)``. Verbatim of the legacy path; the
    chunked variant (:func:`_forward_rollout_chunked`) must match it up to fp reassociation.
    """
    Fin = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
    Fin = Fin.index_put((torch.tensor([0], device=device), torch.tensor([0], device=device)),
                        torch.ones(1, dtype=dtype, device=device))
    vis = torch.zeros(n, dtype=dtype, device=device)
    c_hat = torch.zeros((), dtype=dtype, device=device)
    ent = torch.zeros((), dtype=dtype, device=device)      # mass-weighted expected transition entropy
    bb, jj = torch.where(feas_b)                            # feasible (load, customer) pairs
    tgt_node = (jj + 1)
    tgt_load = bb + dem[jj]
    for _step in range(maxlen):
        m = Fin[0:n + 1, :]                                # (n+1, Q+1) mass at (u, b)
        if float(m.sum()) < 1e-9:
            break
        gate = torch.log(torch.clamp(1.0 - vis, min=1e-6)).view(1, 1, n)        # discourage revisits
        logit_c = A_term.view(n + 1, 1, n) + B_term.view(1, Q + 1, n) + gate    # (n+1, Q+1, n)
        logit_c = logit_c.masked_fill(~feas_b.view(1, Q + 1, n), NEG)
        logit_c = logit_c.masked_fill(self_mask.view(n + 1, 1, n), NEG)         # no immediate self-loop (match backward; the soft vis-gate alone leaks 0-cost dual-re-earning loops)
        logit_s = s_logit.view(n + 1, 1, 1).expand(n + 1, Q + 1, 1)
        logits = torch.cat([logit_c, logit_s], dim=2)                           # (n+1, Q+1, n+1)
        P = torch.softmax(logits, dim=2)
        Pc, Ps = P[:, :, 0:n], P[:, :, n]
        c_hat = c_hat + torch.einsum('ub,ubj,uj->', m, Pc, dist_uv) \
                      + torch.einsum('ub,ub,u->', m, Ps, dist_to_sink)
        if return_entropy:
            # H(P[u,b,.]) = logZ - sum_k P*logit_k ; masked entries (logit=NEG, P=0) add 0 (NEG
            # is finite, so 0*NEG=0, no NaN). Mass-weighted -> expected entropy of the route's
            # next-step law; summed over steps. tau-scaled by the caller (MaxEnt: maximize H).
            logZ = torch.logsumexp(logits, dim=2)                              # (n+1, Q+1)
            H_ub = logZ - (P * logits).sum(2)
            ent = ent + (m * H_ub).sum()
        inflow = torch.einsum('ub,ubj->bj', m, Pc)                              # (Q+1, n)
        vis = vis + inflow.sum(0)
        Fin = torch.zeros_like(Fin).index_put((tgt_node, tgt_load), inflow[bb, jj], accumulate=True)

    # If the rollout hit maxlen (or broke) with mass still in transit at customers, that mass
    # never reached the absorbing sink, so its final return-to-depot leg was never charged. Charge
    # it now as a direct return (mirrors the sink-absorbing arc). Well-terminated routes have
    # Fin ~ 0 here, so this only adds the genuinely-missing leg and leaves them untouched.
    c_hat = c_hat + (Fin[0:n + 1, :].sum(1) * dist_to_sink).sum()
    return vis.clamp(max=1.0), c_hat, (ent if return_entropy else None)


# ================================================================================================
# Lossless chunked dense Bellman for the elementary rollout (soft_pricer_chunked.md)
# ================================================================================================

def _score_customer_chunk(A_c, B_c, gate_c, feas_c, self_c):
    """Transition score for ONE destination-customer chunk of the elementary forward rollout.

    All-tensor args (so the chunk body can be gradient-checkpointed without closing over
    differentiable tensors). Reproduces the dense ``logit_c`` (full path) restricted to the chunk:

      A_c    : (n+1, w)  normalized ``(-dist+q)/tau``           (source u x chunk customer j)
      B_c    : (Q+1, w)  normalized guide ``(-V[j, b+d_j])/tau`` (load b x chunk customer j)
      gate_c : (w,)      ``log(1 - vis_j)`` visited gate (STEP-START vis -- never the in-step update)
      feas_c : (Q+1, w)  capacity feasibility ``b + d_j <= Q``
      self_c : (n+1, w)  immediate self-loop mask ``u == j``

    Returns ``score (n+1, Q+1, w)``, masked with finite ``NEG`` on invalid transitions.
    """
    nn1, w = A_c.shape
    Qn1 = B_c.shape[0]
    score = A_c.view(nn1, 1, w) + B_c.view(1, Qn1, w) + gate_c.view(1, 1, w)
    score = score.masked_fill(~feas_c.view(1, Qn1, w), NEG)
    score = score.masked_fill(self_c.view(nn1, 1, w), NEG)
    return score


def _chunk_lse(A_c, B_c, gate_c, feas_c, self_c):
    """Pass 1 (per chunk): partial log-sum-exp over the chunk's customers -> ``(n+1, Q+1)``."""
    return torch.logsumexp(_score_customer_chunk(A_c, B_c, gate_c, feas_c, self_c), dim=2)


def _chunk_accum(A_c, B_c, gate_c, feas_c, self_c, logZ, m, dist_c, return_entropy):
    """Pass 2 (per chunk): policy contributions, given the combined ``logZ``. Returns small tensors
    (no full ``(n+1,Q+1,n)`` tensor leaves the function -> recomputed in backward when checkpointed).

      c_step   : scalar   expected arc cost into this chunk (TRUE distance ``dist_c``)
      inflow_c : (Q+1, w) expected customer inflow ``sum_u m[u]*p(u,b,j)``
      PL_step  : (n+1,Q+1) ``sum_j p*score`` for the entropy term (only if ``return_entropy``)
    """
    score = _score_customer_chunk(A_c, B_c, gate_c, feas_c, self_c)   # (n+1, Q+1, w)
    p_c = torch.exp(score - logZ.unsqueeze(-1))                       # (n+1, Q+1, w)
    c_step = torch.einsum('ub,ubj,uj->', m, p_c, dist_c)
    inflow_c = torch.einsum('ub,ubj->bj', m, p_c)                     # (Q+1, w)
    if return_entropy:
        return c_step, inflow_c, (p_c * score).sum(2)
    return c_step, inflow_c


def _forward_rollout_chunked(A_term, B_term, s_logit, feas_b, self_mask, dist_uv, dist_to_sink,
                             dem, n, Q, maxlen, chunk_size, chunk_checkpoint, return_entropy,
                             dtype, device):
    """Chunked-over-destination-customer form of the elementary forward rollout.

    Mathematically identical to :func:`_forward_rollout_full` up to floating-point reassociation
    (chunked logsumexp + ``softmax = exp(score - logZ)``). Never materializes the ``(n+1, Q+1, n)``
    transition tensor: only ``(n+1, Q+1, w)`` per chunk, recomputed in backward when
    ``chunk_checkpoint`` and grad is enabled. ``vis``/``Fin``/residual updates match the full path
    exactly (``inflow`` is reassembled to ``(Q+1, n)`` -- O(n*Q), not the O(n^2*Q) bottleneck).
    """
    Fin = torch.zeros(n + 2, Q + 1, dtype=dtype, device=device)
    Fin = Fin.index_put((torch.tensor([0], device=device), torch.tensor([0], device=device)),
                        torch.ones(1, dtype=dtype, device=device))
    vis = torch.zeros(n, dtype=dtype, device=device)
    c_hat = torch.zeros((), dtype=dtype, device=device)
    ent = torch.zeros((), dtype=dtype, device=device)
    bb, jj = torch.where(feas_b)                            # feasible (load, customer) pairs
    tgt_node = (jj + 1)
    tgt_load = bb + dem[jj]
    use_ckpt = bool(chunk_checkpoint) and torch.is_grad_enabled()
    s_col = s_logit.view(n + 1, 1)                          # (n+1, 1) sink logit (independent of b)
    for _step in range(maxlen):
        m = Fin[0:n + 1, :]                                # (n+1, Q+1) mass at (u, b)
        if float(m.sum()) < 1e-9:
            break
        gate = torch.log(torch.clamp(1.0 - vis, min=1e-6))  # (n,) STEP-START visited gate
        # ---- Pass 1: logZ over {customers (chunked), sink} ----
        parts = [s_col.expand(n + 1, Q + 1)]
        for j0 in range(0, n, chunk_size):
            j1 = min(j0 + chunk_size, n)
            args = (A_term[:, j0:j1], B_term[:, j0:j1], gate[j0:j1],
                    feas_b[:, j0:j1], self_mask[:, j0:j1])
            lse_c = _ckpt(_chunk_lse, *args, use_reentrant=False) if use_ckpt else _chunk_lse(*args)
            parts.append(lse_c)
        logZ = torch.logsumexp(torch.stack(parts, dim=0), dim=0)   # (n+1, Q+1)
        # ---- Pass 2: accumulate policy expectations (sink terms charged ONCE) ----
        Ps = torch.exp(s_col - logZ)                        # (n+1, Q+1)
        c_hat = c_hat + torch.einsum('ub,ub,u->', m, Ps, dist_to_sink)
        PL = (Ps * s_col) if return_entropy else None       # (n+1, Q+1)
        inflow_chunks = []
        for j0 in range(0, n, chunk_size):
            j1 = min(j0 + chunk_size, n)
            args = (A_term[:, j0:j1], B_term[:, j0:j1], gate[j0:j1],
                    feas_b[:, j0:j1], self_mask[:, j0:j1], logZ, m, dist_uv[:, j0:j1], return_entropy)
            out = _ckpt(_chunk_accum, *args, use_reentrant=False) if use_ckpt else _chunk_accum(*args)
            c_hat = c_hat + out[0]
            inflow_chunks.append(out[1])
            if return_entropy:
                PL = PL + out[2]
        inflow = torch.cat(inflow_chunks, dim=1)            # (Q+1, n)
        vis = vis + inflow.sum(0)
        if return_entropy:
            ent = ent + (m * (logZ - PL)).sum()
        Fin = torch.zeros_like(Fin).index_put((tgt_node, tgt_load), inflow[bb, jj], accumulate=True)

    c_hat = c_hat + (Fin[0:n + 1, :].sum(1) * dist_to_sink).sum()   # residual return-to-depot leg
    return vis.clamp(max=1.0), c_hat, (ent if return_entropy else None)
