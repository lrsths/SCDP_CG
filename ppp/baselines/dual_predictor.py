"""B2 center: a per-customer dual regressor in the style of Kraul et al. (2023) SPARSE.

Kraul's SPARSE model predicts one item's optimal dual from 5 instance-only features with a
2x7 MLP (scikit-learn, MSE). The CVRP port keeps that shape: one row per customer, features
from the instance alone, computed once before CG. Substitutions (documented in the
experiment setup):

  * target  r_i = pi_i / (2 d_0i), in [0, 1] because the singleton route bounds pi_i
    (Kraul clips CSP duals to [0, 1], the cost of a roll); prediction is clipped, rescaled;
  * features: Kraul's size rank / size / demand share / extreme sizes / density become the
    depot-distance rank and ratio, demand/Q and demand share, min and mean depot distance
    relative to the max, and fleet density sum(q)/Q/n; plus 3 local-geometry features (mean
    distance to the 1/3/5 nearest customers over d_0i), because a CVRP dual depends on
    neighbours, which a 1D item size does not have;
  * no monotone post-processing: length ordering has no CVRP analog.
"""
import numpy as np

FEATURES = ["rank_d0", "d0_over_max", "q_over_Q", "q_share", "d0min_over_max",
            "d0mean_over_max", "fleet_density", "nn1_over_d0", "nn3_over_d0", "nn5_over_d0"]


def customer_features(distance, demand, capacity, n):
    """(n, 10) feature matrix and the scale 2 d_0i used for the target."""
    D = np.asarray(distance, dtype=float)[:n + 1, :n + 1]
    q = np.asarray(demand, dtype=float)[1:n + 1]
    d0 = D[0, 1:]
    dmax = max(float(d0.max()), 1e-9)
    rank = np.empty(n)
    rank[np.argsort(d0, kind="stable")] = np.arange(1, n + 1)
    C = D[1:, 1:].copy()
    np.fill_diagonal(C, np.inf)
    Cs = np.sort(C, axis=1)
    d0s = np.maximum(d0, 1.0)
    nn = [Cs[:, :min(k, n - 1)].mean(axis=1) / d0s if n > 1 else np.zeros(n) for k in (1, 3, 5)]
    X = np.column_stack([
        rank / n, d0 / dmax, q / float(capacity), q / max(float(q.sum()), 1e-9),
        np.full(n, float(d0.min()) / dmax), np.full(n, float(d0.mean()) / dmax),
        np.full(n, float(q.sum()) / float(capacity) / n),
        np.clip(nn[0], 0, 5), np.clip(nn[1], 0, 5), np.clip(nn[2], 0, 5)])
    return X, 2.0 * d0


class SparseDualPredictor:
    """Callable center for BoxPenaltyLoop / RLSCG SPR: cg -> predicted dual (n,)."""

    def __init__(self, path):
        import joblib
        blob = joblib.load(path)
        self.model, self.cfg = blob["model"], blob.get("cfg", {})

    def predict(self, distance, demand, capacity, n):
        X, scale = customer_features(distance, demand, capacity, n)
        r = np.clip(self.model.predict(X), 0.0, 1.0)
        return r * scale

    def __call__(self, cg):
        inst = cg.inst
        return self.predict(inst.distance, inst.demand, inst.capacity, cg.n)
