"""LIGHT as the training pricer, so train and deploy use the SAME column generator.

RouteOpt's LIGHT level is a bucket-graph labeling with NO dominance that keeps the top-B
routes by reduced cost (`MaxNumRoutesInLighterHeur`). Deployment guides only that level
(`NCP_GUIDE_LEVELS=light`), so a guide trained against the exact ESPPRC or against the A*
enumerator is trained against a pricer it will never meet.

The C++ LIGHT cannot be called from Python -- the sidecar protocol runs C++ -> Python, not
the reverse -- so this uses `ncp/soft_light.py::_run_light_beam`, the repo's Python mirror
of it (same contract: bucket-graph beam, no dominance, top-B by rc). It generates ON-POLICY
at whatever price the model currently emits, which a harvested candidate bank cannot do.

Unlike `ncp/perturb_es.Pricer` this keeps the visit-order sequences, because ppp's
perturbation needs the arc-level representation z_x.
"""

import numpy as np
import torch

from ncp.soft_light import build_light_graph, _run_light_beam
from ncp.soft_pricer import pad_distance
from ncp.features import euclid_int

from .enumerate import arc_id_table, n_arcs


class LightPricer:
    """Mirror of RouteOpt LIGHT over one instance; `pool(q)` generates at any price."""

    def __init__(self, coords, demand, capacity, *, beam_width=16, pool_size=128,
                 knn=10, graph_mode="knn"):
        coords = np.asarray(coords, dtype=float)
        n = coords.shape[0] - 1
        self.n = n
        dpad = pad_distance(euclid_int(coords)).to(torch.float64)
        S = n + 1
        self.scale = float(dpad[dpad > 0].mean())
        dist_uv = dpad[0:n + 1, 1:n + 1].numpy()
        self.duv = dist_uv / self.scale
        self.d_true = dist_uv
        dts = dpad[0:n + 1, S].numpy()
        self.dsink = dts / self.scale
        self.dsink_true = dts
        self.dem = np.maximum(np.round(np.asarray(demand, dtype=float)).astype(np.int64), 1)
        self.Q = int(round(float(capacity)))
        # knn, not dense: at n in the hundreds a dense successor list makes the beam
        # quadratic, and RouteOpt's bucket graph is itself sparse.
        self.succ = build_light_graph(self.d_true, self.dem, self.Q, n, graph_mode, knn=knn)
        self.bw, self.ps = int(beam_width), int(pool_size)
        # cached once per instance: rebuilding it per pool is O(n^2) inside the training loop
        self.arc_tab = arc_id_table(n)
        self.d_arcs = n_arcs(n)

    def pool(self, q, L=None):
        """(paths0, rc, A, c) at price `q`, sorted by nondecreasing reduced cost.

        `paths0` are 0-based padded node sequences [0, c.., n+1], the same convention the
        A* enumerator returns, so the two backends are interchangeable downstream.
        """
        q = np.asarray(q, dtype=float)
        A, c, seqs, _ct = _run_light_beam([q / self.scale], self.duv, self.dsink, self.d_true,
                                          self.dsink_true, self.dem, self.Q, self.n,
                                          self.succ, self.bw, self.ps, None)
        if A is None or len(c) == 0:
            return [], np.zeros(0), np.zeros((0, self.n)), np.zeros(0)
        A = np.asarray(A, dtype=float)
        c = np.asarray(c, dtype=float)
        rc = c - A @ q
        order = np.argsort(rc)
        if L is not None:
            order = order[:int(L)]
        paths0 = [[0] + [int(v) + 1 for v in seqs[i]] + [self.n + 1] for i in order]
        return paths0, rc[order], A[order], c[order]
