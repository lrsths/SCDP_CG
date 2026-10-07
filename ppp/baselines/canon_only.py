"""Baseline `qp`: price at the minimum-norm point of the RMP's optimal dual face.

The same canonicalisation PredictorStrategy applies before its network, with the network
removed (the old `PredictorStrategy(scale=0)` arm still ran featurisation and a forward
pass). `min_norm_dual` is imported at call time so ppp/timing.py charges it to `qp_secs`.

Literature: this arm is the interior-point stabilization of Rousseau, Gendreau & Feillet
(2007), "Interior point stabilization for column generation", Operations Research Letters
35(5):660-668 (IPS; VRPTW, Solomon 100-customer R1/C1/RC1). IPS prices at a point of the
SAME set -- the optimal dual face D of the RMP, cut out by complementary slackness (basic
columns tight, rows with slack at pi = 0) -- namely the average of 20 extreme points of D
(10 random u ~ U(0,1)^n, max and min u'pi over D). This arm takes instead the unique
minimum-norm point of D (one QP, deterministic). Both replace the solver's arbitrary vertex
of D by a canonical point of D; they differ in WHICH point (IPS's average lies in the
relative interior, the min-norm point may sit on D's relative boundary).
"""
import numpy as np


class CanonOnlyStrategy:
    def __init__(self, nonneg: bool = True):
        self.nonneg = bool(nonneg)

    def bind(self, enumerator, demand, capacity):
        return self

    def __call__(self, lam, state):
        if state is None or not getattr(state, "phase_one_done", True):
            return None
        from ncp.dual_canon import min_norm_dual
        q, _ = min_norm_dual(np.asarray(lam, dtype=float),
                             np.asarray(state.pool_incidence, dtype=float),
                             np.asarray(state.pool_cost, dtype=float),
                             np.asarray(state.pool_y, dtype=float), nonneg=self.nonneg)
        return q
