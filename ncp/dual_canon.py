"""Min-norm dual canonicalization: replace an arbitrary optimal RMP dual (an arbitrary
VERTEX of the degenerate optimal-dual face that the LP solver happens to return) with the
UNIQUE, face-canonical min-norm point of that face.

Motivation. The set-covering RMP dual is non-unique at ~87% of harvested n=35 states -- the
optimal dual spans a ~5-dim face (``scripts/diag_dual_face.py``). The deploy guide adds a GNN
correction ON TOP of this dual, ``q = lambda + alpha*(delta + g)``, so an arbitrary vertex
makes the guide's behavior depend on the solver's pivoting -- a source of instability and a
likely contributor to the alpha=1 overshoot. Canonicalizing ``lambda`` to the min-norm point
of its optimal face removes that arbitrariness with a vertex-INDEPENDENT choice, applied
identically at train (state ``lam0``) and deploy (live dual) so there is no train/serve skew.

The min-norm dual is the solution of the (convex) QP

    min_lambda  ||lambda||^2
    s.t.  a_r . lambda = c_r      for active columns r (y_r > 0)     [optimal-face equalities]
          lambda_i = 0            for over-covered customers i        [covering compl. slack]
          a_p . lambda <= c_p     for every column p                  [dual feasibility]
          lambda >= 0             (covering; dropped for set-partitioning, nonneg=False)

The equalities pin lambda to the OPTIMAL face (so it stays an optimal dual, same LP bound);
the inequalities keep it dual-FEASIBLE. The min-norm objective picks the unique central point
of that face. ``lam0`` is always feasible for this QP, so it is always solvable. A closed-form
projection onto the equality face is tried first and used when it already satisfies the
inequalities (~35% of states); otherwise the QP is solved (Gurobi native QP, ~3x faster than
cvxpy and matching the solver already present at deploy in ``cvrp_cg`` master + RouteOpt;
cvxpy is kept as a fallback when gurobipy is unavailable).

Correctness is unaffected regardless: like every dual strategy this only changes WHICH dual we
price at; CG convergence is still certified by exact pricing at the true ``lambda`` (Design A).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _face_system(A, c, y, y_tol, cov_tol, nonneg):
    """Optimal-face equalities (M lam = b) and the over-covered index set."""
    n = A.shape[1]
    S = np.where(y > y_tol)[0]                               # active columns (supp x*)
    rows, rhs = [], []
    if S.size:
        rows.append(A[S]); rhs.append(c[S])
    over = np.zeros(0, dtype=int)
    if nonneg:                                              # covering: over-covered lam_i = 0
        over = np.where((A.T @ y) > 1.0 + cov_tol)[0]
        if over.size:
            E = np.zeros((over.size, n)); E[np.arange(over.size), over] = 1.0
            rows.append(E); rhs.append(np.zeros(over.size))
    M = np.vstack(rows) if rows else np.zeros((0, n))
    b = np.concatenate(rhs) if rhs else np.zeros(0)
    return M, b, S, over


_GUROBI_ENV = None


def _gurobi_env():
    """Lazily create one shared Gurobi Env (silent) reused across all QP solves."""
    global _GUROBI_ENV
    if _GUROBI_ENV is None:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        # Same reasoning as the master: this QP runs once per CG iteration per guided arm,
        # so a concurrent solve here is pure oversubscription in a sharded sweep.
        env.setParam("Threads", 1)
        env.start()
        _GUROBI_ENV = env
    return _GUROBI_ENV


def _qp_min_norm_gurobi(A, c, S, over, nonneg):
    """Exact min-norm dual on the optimal face via gurobipy (native QP, shared Env).

    Returns None if gurobipy/license is unavailable or the solve is not optimal, so the caller
    can fall back to cvxpy. ~3x faster than cvxpy and no per-shape recompile long tail; this is
    the Gurobi already used by the deploy master (``cvrp_cg``) and RouteOpt.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
        env = _gurobi_env()
    except Exception:
        return None
    n = A.shape[1]
    m = None
    try:
        m = gp.Model(env=env)
        lam = m.addMVar(n, lb=(0.0 if nonneg else -GRB.INFINITY), ub=GRB.INFINITY)
        m.setObjective(lam @ lam, GRB.MINIMIZE)
        m.addConstr(A @ lam <= c)                           # dual feasibility
        if S.size:
            m.addConstr(A[S] @ lam == c[S])                 # optimal-face equalities
        if nonneg and over.size:
            for i in over:
                lam[int(i)].ub = 0.0                        # over-covered lambda_i = 0
        m.optimize()
        return None if m.Status != GRB.OPTIMAL else np.asarray(lam.X, dtype=float)
    except Exception:
        return None
    finally:
        if m is not None:
            m.dispose()


def _qp_min_norm_cvxpy(A, c, S, over, nonneg):
    """Exact min-norm dual on the optimal face via cvxpy. Returns None on solver failure."""
    try:
        import cvxpy as cp
    except Exception:
        return None
    n = A.shape[1]
    v = cp.Variable(n)
    cons = [A[S] @ v == c[S]] if S.size else []
    cons.append(A @ v <= c)
    if nonneg:
        cons.append(v >= 0)
        if over.size:
            cons.append(v[over] == 0)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(v)), cons)
    try:
        prob.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8, max_iter=20000, verbose=False)
    except Exception:
        try:
            prob.solve(verbose=False)                       # default solver fallback
        except Exception:
            return None
    return None if v.value is None else np.asarray(v.value, dtype=float)


def _qp_min_norm_gurobi_lazy(A, c, S, over, nonneg, lam0,
                             seed=512, per_round=512, max_rounds=32, tol=1e-9):
    """Same optimum as `_qp_min_norm_gurobi`, with the dual-feasibility rows generated LAZILY.

    The QP carries one inequality `a_p . lam <= c_p` per POOL COLUMN, and the pool grows by
    ~50 columns per CG iteration, so by late CG the model has tens of thousands of rows of
    which only the few binding ones matter. Measured on X-n176-k26 (n=175): 811 ms per call
    at iteration 80 rising to ~12.6 s by iteration 285, i.e. 82% of a guided run's entire
    wall clock -- the canonicalization, not the pricer, was what made the guide look slow.

    Correctness is the standard cutting-plane argument, not an approximation: dropping
    constraints ENLARGES the feasible set, so the relaxed optimum is a lower bound on
    ||lam||^2; if that optimum satisfies every dropped row it is feasible for the full
    problem, and a feasible point attaining a lower bound is optimal. The loop therefore
    exits only when no row is violated, and falls back to the full solve if it ever runs out
    of rounds.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
        env = _gurobi_env()
    except Exception:
        return None
    P, n = A.shape
    r0 = c - A @ np.asarray(lam0, dtype=float)          # slack at the incoming dual
    W = np.zeros(P, dtype=bool)
    W[np.argsort(r0)[:min(seed, P)]] = True             # tightest rows first
    if S.size:
        W[S] = True
    m = None
    try:
        for _ in range(max_rounds):
            idx = np.flatnonzero(W)
            m = gp.Model(env=env)
            lam = m.addMVar(n, lb=(0.0 if nonneg else -GRB.INFINITY), ub=GRB.INFINITY)
            m.setObjective(lam @ lam, GRB.MINIMIZE)
            m.addConstr(A[idx] @ lam <= c[idx])
            if S.size:
                m.addConstr(A[S] @ lam == c[S])
            if nonneg and over.size:
                for i in over:
                    lam[int(i)].ub = 0.0
            m.optimize()
            if m.Status != GRB.OPTIMAL:
                return None
            x = np.asarray(lam.X, dtype=float)
            m.dispose(); m = None
            viol = c - A @ x
            bad = np.flatnonzero(viol < -tol)
            if bad.size == 0:
                return x                                 # feasible everywhere => optimal
            W[bad[np.argsort(viol[bad])[:per_round]]] = True
        return None                                      # ran out of rounds -> full solve
    except Exception:
        return None
    finally:
        if m is not None:
            m.dispose()


def _qp_min_norm(A, c, S, over, nonneg, lam0=None):
    """Exact min-norm dual: lazy Gurobi QP, then the full QP, then cvxpy. None if all fail."""
    if lam0 is not None and A.shape[0] > 1024:
        lam = _qp_min_norm_gurobi_lazy(A, c, S, over, nonneg, lam0)
        if lam is not None:
            return lam
    lam = _qp_min_norm_gurobi(A, c, S, over, nonneg)
    if lam is not None:
        return lam
    return _qp_min_norm_cvxpy(A, c, S, over, nonneg)


def min_norm_dual(lam: np.ndarray, A: np.ndarray, c: np.ndarray, y: np.ndarray, *,
                  y_tol: float = 1e-7, cov_tol: float = 1e-6, feas_tol: float = 1e-7,
                  nonneg: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
    """Canonicalize dual ``lam`` to the min-norm point of its optimal face (see module doc).

    lam : (n,)   solver dual (an arbitrary optimal vertex under degeneracy).
    A   : (P, n) RMP column incidences a_p.
    c   : (P,)   column costs c_p.
    y   : (P,)   RMP primal (column LP values); supp(y) = active columns.
    nonneg      : covering master (lambda >= 0, over-covered lambda_i = 0). False for the
                  free-signed set-partitioning formulation.

    Returns ``(lam_canon, diag)`` with diag {shift, face_dim, n_active, n_over, used_qp, feas}.
    On any failure it returns ``lam`` unchanged (safe: canonicalization only proposes an anchor).
    """
    lam = np.asarray(lam, dtype=float)
    A = np.asarray(A, dtype=float)
    c = np.asarray(c, dtype=float)
    y = np.asarray(y, dtype=float)
    n = lam.shape[0]
    diag = {"shift": 0.0, "face_dim": 0, "n_active": 0, "n_over": 0,
            "used_qp": 0.0, "feas": 0.0}
    if A.ndim != 2 or A.shape[0] == 0:
        return lam.copy(), diag

    M, b, S, over = _face_system(A, c, y, y_tol, cov_tol, nonneg)
    if M.shape[0] == 0:                                     # no equalities -> unconstrained
        return lam.copy(), diag
    scale = max(float(np.mean(np.abs(c))), 1e-9)

    # closed-form min-norm on the equality face; use it if it is already dual-feasible.
    lam_star, _res, rank, _sv = np.linalg.lstsq(M, b, rcond=None)
    feas = float(np.max(A @ lam_star - c)) / scale          # <=0 => dual-feasible
    nn = (0.0 if not nonneg else float(-np.min(lam_star)) / scale)
    used_qp = 0.0
    if feas <= feas_tol and nn <= feas_tol:
        lam_canon = lam_star
    else:
        lam_canon = _qp_min_norm(A, c, S, over, nonneg, lam0=lam)
        used_qp = 1.0
        if lam_canon is None:                              # solver failed -> keep lam0 (safe)
            diag.update(face_dim=int(n - rank), n_active=int(S.size), n_over=int(over.size),
                        used_qp=used_qp, feas=feas)
            return lam.copy(), diag

    final_feas = float(np.max(A @ lam_canon - c)) / scale
    diag.update(shift=float(np.linalg.norm(lam_canon - lam)),
                face_dim=int(n - rank), n_active=int(S.size), n_over=int(over.size),
                used_qp=used_qp, feas=final_feas)
    return lam_canon, diag
