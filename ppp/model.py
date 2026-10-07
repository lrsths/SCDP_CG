"""The proposal-price predictor: `y_tilde = y + Delta_theta(phi)`  (paper eq. 17).

Backbone is reused verbatim (`ncp.model.EdgeNodeGNN`, 130k params) -- nothing about the
architecture is new here. What IS new is the parametrization, and the change is the whole
point of the method:

    y_tilde = y_bar + mean|y_bar| * g_theta          <- UNBOUNDED

Our existing guide uses `dir_dual`, which normalizes `g` to a unit-RMS direction and hands
the magnitude to a hand-tuned `alpha`. That was forced: the straight-through loss is
invariant to affine rescaling of the reduced costs, so it cannot see the step size at all
(memo `st-loss-is-blind-to-step-size`), and an unbounded head once blew `q` to 26x||lam||
on the X-set.

Neither applies here. `L_{lambda,tau}` carries an explicit `||y_tilde - y||^2 / (2*lambda)`
term, so the objective both bounds the step and CHOOSES it. Projecting the magnitude away
would delete the quantity the target is defined by. The `mean|y_bar|` factor is kept only
to make the head dimensionless (INVARIANT 2: the parametrization must be dual-relative).
"""

import numpy as np
import torch

from ncp.features import featurize, to_pyg_data


def proposal_dual(model, item, *, knn: int = 10, device="cpu", encoder="geometric",
                  col_filter="all"):
    """Return `(y_tilde, y_bar_tensor, u, g)`; `g` is the raw dimensionless head output.

    `encoder="geometric"` is `ncp.model.EdgeNodeGNN` on the customer kNN graph;
    `encoder="bipartite"` is `ppp.bipartite.BipartiteGNN` on the RMP's row/column graph.
    Both emit one scalar per customer, so everything downstream is identical.
    """
    st = item["state"]
    n = int(st["n"])
    lam_bar = np.asarray(item["lam_bar"], dtype=float)
    if encoder == "bipartite":
        from .bipartite import build_bipartite
        d = build_bipartite(st["coords"], st["demand"], st["capacity"], st["A_disc"],
                            st["c_disc"], st["pool_y"], lam_bar, dist=item.get("dist"),
                            col_filter=col_filter)
        d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}
        g = model(d).double()
        u = float(np.abs(lam_bar).mean())
        u = u if u > 1e-12 else float(d["scale"])
        lam_t = torch.as_tensor(lam_bar, dtype=torch.float64, device=g.device)
        return lam_t + u * g, lam_t, u, g
    feat = featurize(
        n=n, capacity=st["capacity"], coords=st["coords"], demand=st["demand"],
        lam=lam_bar, pool_incidence=st["A_disc"], pool_y=st["pool_y"],
        delta_local=np.zeros(n, dtype=np.float64), iteration=int(st["iteration"]),
        fleet_hint=int(st.get("fleet_hint", 0)), knn=knn, dist=item.get("dist"))
    g = model(to_pyg_data(feat).to(device))[1:n + 1].double()
    u = float(np.abs(lam_bar).mean())
    u = u if u > 1e-12 else float(feat["scale"])
    lam_t = torch.as_tensor(lam_bar, dtype=torch.float64, device=g.device)
    return lam_t + u * g, lam_t, u, g


class PredictorStrategy:
    """Deploy-side wrapper: a `dual_strategy` that emits the proposal price."""

    def __init__(self, checkpoint, device="cpu", scale: float = 1.0,
                 canon_dual=None, anchor_raw: bool = False,
                 anchor_beta: float = 1.0, sparsify: float = 0.0,
                 guide_topk: float = 0.0):
        import torch as _t
        blob = _t.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = blob["cfg"]
        if self.cfg.get("encoder", "geometric") == "bipartite":
            from .bipartite import build_bipartite_gnn
            self.model = build_bipartite_gnn(self.cfg)
            self.model.load_state_dict(blob["state_dict"])
            self.model.to(device)
        else:
            from ncp.model import load_model
            self.model, self.cfg = load_model(checkpoint, map_location=device)
        self.model.eval()
        self.device = device
        self.knn = self.cfg.get("dataset_cfg", {}).get("knn", 10)
        # `scale` exists only for a deploy-time sensitivity sweep; the trained model is
        # supposed to pick its own magnitude, so scale=1.0 is the method.
        self.scale = float(scale)
        # Training anchors on `lam0` of states_train_canon.pt, i.e. the min-norm point of
        # the optimal dual FACE. Deploying on the solver's arbitrary optimal vertex instead
        # would be a train/serve skew, and the paper flags exactly this in Section 11
        # ("different RMP-optimal anchors yield different proposal prices").
        # Follow the checkpoint, do not assume. The XML100 line harvests the RAW solver
        # dual, so canonicalising here would be a silent train/deploy skew.
        self.canon_dual = ((self.cfg.get("anchor", "canon") == "canon")
                           if canon_dual is None else bool(canon_dual))
        self.canon_nonneg = (self.cfg.get("master", "covering") == "covering")
        self.encoder = self.cfg.get("encoder", "geometric")
        self.col_filter = self.cfg.get("col_filter", "all")
        # anchor_raw: canonicalise the dual for the network INPUT (which is what removes
        # the train/serve skew) but add the correction back onto the RAW solver dual.
        # Measured motivation (scripts/probe_why_ytilde_is_dear.py, 7 instances x 65
        # states): the canonicalisation step alone costs 2.3x lambda's pricing time and
        # 1.73x its surviving labels, while the network's correction on the raw dual costs
        # 1.08x. The reason is concentration, not magnitude -- the solver's optimal-face
        # VERTEX leaves 22% of duals at exactly zero (35% early in CG), so extending a
        # label through those customers is pure cost and long labels are dominated away;
        # the min-norm point spreads the mass (zero fraction 22% -> 0.5%, Gini 0.48 ->
        # 0.26) so every extension pays for itself and the dominance frontier stops
        # collapsing. Gini(y) is the single best predictor of surviving labels across all
        # duals tried (rho = -0.71, R^2 = 0.73), well ahead of ||y||, |rc1(y)| or the
        # negative-arc count -- and a pure rescaling of lambda, which leaves Gini
        # untouched, costs exactly 1.01x.
        self.anchor_raw = bool(anchor_raw)
        # anchor_beta interpolates the two: the correction is added to
        # lam + beta*(canon(lam) - lam). beta=1 is the method as trained, beta=0 is
        # anchor_raw. It exists because canonicalisation is simultaneously the whole
        # pricing overhead AND (measured) ~80% of the iteration cut, so the useful
        # question is not whether to canonicalise but how far.
        self.anchor_beta = float(anchor_beta)
        # sparsify: zero the lowest `sparsify` fraction of the PROPOSAL price's entries.
        # Rationale: pricing cost is driven by how SPREAD the dual is (Gini(y), rho=-0.71
        # against surviving labels) -- dominance kills a longer label unless the extra
        # customers' duals pay for the extra arc cost, so entries at zero are what let it
        # prune. Zeroing the least valuable customers restores that pruning while keeping
        # the guide's ranking of which customers matter. Safe at any level: this only
        # changes WHERE we look; lambda still certifies.
        self.sparsify = float(sparsify)
        # guide_topk: a gentler version of `sparsify`. Instead of zeroing the least
        # valuable customers -- which leaves the proposal pool with a COVERAGE HOLE, since
        # no route will want to visit a zero-dual customer -- apply the whole correction
        # (canonicalisation included) only on the top `guide_topk` fraction of customers
        # ranked by |q_i - lambda_i|, and leave the rest at the solver's own dual. That
        # restores sparsity from lambda's own 22% zeros rather than manufacturing new ones.
        self.guide_topk = float(guide_topk)

    def _topk(self, q, lam_raw):
        """Keep the correction only where the guide disagrees most with the raw dual."""
        f = self.guide_topk
        if f <= 0.0 or f >= 1.0:
            return q
        d = np.abs(q - lam_raw)
        k = int(round(f * len(q)))
        if k <= 0:
            return np.array(lam_raw, dtype=float, copy=True)
        out = np.array(lam_raw, dtype=float, copy=True)
        keep = np.argpartition(d, len(d) - k)[len(d) - k:]
        out[keep] = q[keep]
        return out

    def _sparsify(self, q):
        """Zero the lowest `sparsify` fraction of entries, keeping the rest untouched."""
        if self.sparsify <= 0.0:
            return q
        k = int(round(self.sparsify * len(q)))
        if k <= 0:
            return q
        if k >= len(q):
            return np.zeros_like(q)
        out = np.array(q, dtype=float, copy=True)
        out[np.argpartition(q, k - 1)[:k]] = 0.0
        return out

    def _anchor(self, lam_raw, lam_canon):
        """Where the correction is added: the raw dual, the canonical one, or between."""
        if self.anchor_raw:
            return lam_raw
        b = self.anchor_beta
        return lam_canon if b >= 1.0 else lam_raw + b * (lam_canon - lam_raw)

    def bind(self, enumerator, demand, capacity):
        return self

    def __call__(self, lam, state):
        if state is None or not getattr(state, "phase_one_done", True):
            return None
        n = int(state.n)
        lam = np.asarray(lam, dtype=float)
        lam_raw = lam
        A = np.asarray(state.pool_incidence, dtype=float)
        if self.canon_dual:
            from ncp.dual_canon import min_norm_dual
            lam, _ = min_norm_dual(lam, A, np.asarray(state.pool_cost, dtype=float),
                                   np.asarray(state.pool_y, dtype=float),
                                   nonneg=self.canon_nonneg)
        if self.encoder == "bipartite":
            from .bipartite import build_bipartite
            d = build_bipartite(state.coords, state.demand, state.capacity, A,
                                np.asarray(state.pool_cost, dtype=float),
                                np.asarray(state.pool_y, dtype=float), lam,
                                col_filter=self.col_filter)
            d = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in d.items()}
            with torch.no_grad():
                g = self.model(d).cpu().numpy()
            u = float(np.abs(lam).mean()) or float(d["scale"])
            base = self._anchor(lam_raw, lam)
            q = base + self.scale * u * np.asarray(g, dtype=float)
            return self._sparsify(self._topk(q, lam_raw))
        feat = featurize(
            n=n, capacity=state.capacity, coords=state.coords, demand=state.demand,
            lam=lam, pool_incidence=state.pool_incidence, pool_y=state.pool_y,
            delta_local=np.zeros(n, dtype=np.float64), iteration=int(state.iteration),
            fleet_hint=int(getattr(state, "fleet_hint", 0)), knn=self.knn)
        with torch.no_grad():
            g = self.model(to_pyg_data(feat).to(self.device))[1:n + 1].cpu().numpy()
        u = float(np.abs(lam).mean()) or float(feat["scale"])
        base = self._anchor(lam_raw, lam)
        q = base + self.scale * u * np.asarray(g, dtype=float)
        return self._sparsify(self._topk(q, lam_raw))
