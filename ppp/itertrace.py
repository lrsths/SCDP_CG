"""Per-iteration trace of one CG run (final-table instrumentation, 2026-09-19).

SHARED VERBATIM with NCP_CG_VRPTW/ppp/itertrace.py and NCP_CG_CSP/ppp/itertrace.py; each
solver supplies `snap()`, a dict of CUMULATIVE counters over FIELDS, and calls `begin()` at
the top of every CG iteration (main loop and the stabilization loops alike) and `finish()`
when the solve returns. Row k of the trace is the difference of two snapshots, so it holds
everything spent from the start of iteration k to the start of k + 1 -- the RMP solve(s),
every pricing call, the guide / QP / baseline model -- and the per-iteration columns sum to
the run's totals by construction.

    rmp_s          RMP LP solves (all of them in the iteration: re-solves, box re-centering,
                   PDCGM barrier)
    pp_lam_s       pricing at the TRUE RMP dual (plain CG, fallback, race lambda call,
    n_pp_lam       certification)
    pp_q_s         pricing anywhere else: our query price, a baseline's stabilized /
    n_pp_q         smoothed / penalized / interior point
    cols_lam       genuinely new columns from lambda calls
    cols_q         genuinely new columns from query calls
    qp_s           min-norm QP (our canon anchor, the qp baseline)
    gnn_s          our network: state featurization + forward pass
    model_s        a baseline's own model: B2 / B3 predictor, IPS face LPs
    race_saved_s   race schedules: the simulated second server's saving (serial - parallel)
    pp_light_s     the same pricing seconds, split by the LADDER RUNG instead of the dual:
    pp_exact_s     under RouteOpt's stock ladder `light` is keep-30 / no dominance and
    n_pp_light     `exact` is cap-1000 / full dominance (the rung that certifies). A solver
    n_pp_exact     whose pricer has no rungs simply never reports them, and they stay 0.

Column sources: a pricing call registers the route list it returns with its tag; an absorb
of that same list is counted under it (the race absorbs the query pool AFTER the lambda
call, so "the last call" alone would misfile it); any other list (a filtered subset) falls
back to the tag of the most recent pricing call.
"""
FIELDS = ("rmp_s", "pp_lam_s", "pp_q_s", "n_pp_lam", "n_pp_q", "cols_lam", "cols_q",
          "qp_s", "gnn_s", "model_s", "race_saved_s",
          "pp_light_s", "pp_exact_s", "n_pp_light", "n_pp_exact")
INT_FIELDS = ("n_pp_lam", "n_pp_q", "cols_lam", "cols_q", "n_pp_light", "n_pp_exact")


class IterTrace:
    def __init__(self, snap):
        self.snap = snap
        self.rows = {k: [] for k in FIELDS}
        self.prev = None
        self.tag = "lam"
        self._reg = {}
        self.cols = {"lam": 0, "q": 0}

    def begin(self):
        cur = self.snap()
        if self.prev is not None:
            for k in FIELDS:
                self.rows[k].append(cur.get(k, 0.0) - self.prev.get(k, 0.0))
        self.prev = cur
        self._reg.clear()

    def finish(self):
        if self.prev is not None:
            self.begin()
            self.prev = None

    def priced(self, routes, tag):
        self.tag = tag
        if routes is not None:
            self._reg[id(routes)] = (tag, routes)

    def added(self, routes, n_new):
        ent = self._reg.get(id(routes))
        tag = ent[0] if ent is not None and ent[1] is routes else self.tag
        self.cols[tag] += int(n_new)

    def export(self):
        out = {}
        for k in FIELDS:
            if k in INT_FIELDS:
                out[k] = [int(round(x)) for x in self.rows[k]]
            else:
                out[k] = [round(float(x), 6) for x in self.rows[k]]
        return out


class StrategyClock:
    """Running QP / network seconds read off a dual strategy's `.timing` list (CVRPTW/CSP:
    (t_canon, t_graph, t_gnn[, pool]) tuples, or bare floats = QP only). The list may be
    shared across runs in a worker, so only entries appended since the last read count."""

    def __init__(self, strategy):
        self.tm = getattr(strategy, "timing", None)
        self.i, self.qp, self.gnn = (len(self.tm) if self.tm is not None else 0), 0.0, 0.0

    def read(self):
        if self.tm is not None:
            while self.i < len(self.tm):
                e = self.tm[self.i]
                if isinstance(e, (tuple, list)):
                    self.qp += float(e[0])
                    self.gnn += float(e[1]) + (float(e[2]) if len(e) > 2 else 0.0)
                else:
                    self.qp += float(e)
                self.i += 1
        return self.qp, self.gnn
