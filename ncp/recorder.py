"""Stage 0 instrumentation: per-iteration CG state + trajectory recording.

`CGState` is the read-only-ish view the solver hands to a dual strategy and to the
recorder each CG iteration. `TrajectoryRecorder` accumulates one record per iteration
and serializes the whole run as a single NPZ (numeric arrays, CSR-packed for the
ragged per-iteration column pools) plus a JSON header (metadata/scalars). `Recording`
reads it back for metrics and for the Stage-3 supervised dataset.

Indexing convention (matches the rest of the codebase): everything per-customer is
0-indexed over customers 0..n-1, where index i corresponds to customer node (i+1) in
the 0-based node space. `lam[i]`, `q[i]` and incidence column `i` all refer to the
same customer.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class CGState:
    """Snapshot of the CG loop at one iteration.

    Pre-pricing fields are filled before the dual strategy is queried; the strategy
    reads them to compute the corrected dual. Post-pricing fields are filled by the
    solver just before recording and are ignored by strategies.
    """

    # --- pre-pricing (visible to dual strategies) ---
    iteration: int
    n: int
    capacity: float
    lam: np.ndarray                 # (n,) true RMP dual lambda_ell
    rmp_obj: float                  # current RMP LP objective (the lower bound)
    phase_one_done: bool
    pool_incidence: np.ndarray      # (P, n) int8 incidence a_p of current RMP columns
    pool_cost: np.ndarray           # (P,) float true cost c_p
    pool_y: np.ndarray              # (P,) float LP value of each column (fractional coverage)
    demand: np.ndarray              # (n,) customer demands (node i+1)
    coords: np.ndarray              # (n+1, 2) depot (row 0) + customers
    fleet_hint: int = 0

    # --- post-pricing (filled by the solver before recording) ---
    q: Optional[np.ndarray] = None              # (n,) dual actually priced at
    added_incidence: Optional[np.ndarray] = None  # (A, n) int8 columns added this iter
    added_cost: Optional[np.ndarray] = None       # (A,)
    added_reduced_cost: Optional[np.ndarray] = None  # (A,)
    exact_dominance: bool = False               # dominance level of the decisive price
    backstop_used: bool = False                 # exact-@-lambda safeguard fired this iter
    espprc_calls_this_iter: int = 0
    wall: Dict[str, float] = field(default_factory=dict)  # {master, strategy, pricing, batch}


class TrajectoryRecorder:
    """Accumulate per-iteration CG records and serialize a run."""

    def __init__(self, header: Optional[dict] = None):
        self.header: dict = dict(header or {})
        self._rows: List[CGState] = []

    def log_iteration(self, state: CGState) -> None:
        self._rows.append(state)

    def finalize(self, result) -> None:
        """Attach run-level outcome fields (a `cvrp_cg.solver.CGResult`)."""
        self.header.update(
            num_iterations=int(getattr(result, "iterations", len(self._rows))),
            final_lp=_to_float(getattr(result, "lp_bound", float("nan"))),
            final_lp_certified=bool(getattr(result, "lp_certified", False)),
            final_ip=_to_float(getattr(result, "ip_objective", None)),
            status=str(getattr(result, "status", "")),
        )

    # ---- serialization ----

    def _pack(self) -> Dict[str, np.ndarray]:
        rows = self._rows
        T = len(rows)
        n = rows[0].n if T else int(self.header.get("n", 0))

        out: Dict[str, np.ndarray] = {}
        out["iteration"] = np.array([r.iteration for r in rows], dtype=np.int64)
        out["phase_one_done"] = np.array([r.phase_one_done for r in rows], dtype=bool)
        out["rmp_obj"] = np.array([r.rmp_obj for r in rows], dtype=np.float64)
        out["exact_dominance"] = np.array([r.exact_dominance for r in rows], dtype=bool)
        out["backstop_used"] = np.array([r.backstop_used for r in rows], dtype=bool)
        out["espprc_calls"] = np.array([r.espprc_calls_this_iter for r in rows], dtype=np.int64)
        out["lam_all"] = (np.stack([r.lam for r in rows]) if T
                          else np.zeros((0, n))).astype(np.float64)
        out["q_all"] = (np.stack([_or_zeros(r.q, n) for r in rows]) if T
                        else np.zeros((0, n))).astype(np.float64)
        for key in ("master", "strategy", "pricing", "batch"):
            out[f"wall_{key}"] = np.array([float(r.wall.get(key, 0.0)) for r in rows],
                                          dtype=np.float64)

        # CSR-packed ragged pools (before each iteration's additions).
        out.update(_csr(rows, "pool_incidence", "pool_cost", "pool_y", n=n, prefix="pool"))
        # CSR-packed ragged additions (this iteration).
        out.update(_csr(rows, "added_incidence", "added_cost", "added_reduced_cost",
                        n=n, prefix="added", third_name="added_rc"))

        # Static per-instance arrays.
        if T:
            out["demand"] = np.asarray(rows[0].demand, dtype=np.float64)
            out["coords"] = np.asarray(rows[0].coords, dtype=np.float64)
        return out

    def to_recording(self) -> "Recording":
        """Pack the run in memory (no disk) for metric extraction during sweeps."""
        arrays = self._pack()
        header = dict(self.header)
        header.setdefault("n", int(self._rows[0].n) if self._rows else 0)
        header.setdefault("total_espprc_calls",
                          int(arrays["espprc_calls"].sum()) if len(self._rows) else 0)
        header.setdefault("total_columns_added",
                          int(arrays["added_ptr"][-1]) if "added_ptr" in arrays else 0)
        return Recording(header, arrays)

    def save(self, dir_path: str) -> str:
        os.makedirs(dir_path, exist_ok=True)
        arrays = self._pack()

        total_columns = int(arrays["added_ptr"][-1]) if "added_ptr" in arrays else 0
        self.header.setdefault("n", int(self._rows[0].n) if self._rows else 0)
        self.header.update(
            total_espprc_calls=int(arrays["espprc_calls"].sum()) if len(self._rows) else 0,
            total_columns_added=total_columns,
        )
        np.savez_compressed(os.path.join(dir_path, "traj.npz"), **arrays)
        with open(os.path.join(dir_path, "header.json"), "w") as f:
            json.dump(self.header, f, indent=2, default=_json_default)
        return dir_path

    @classmethod
    def load(cls, dir_path: str) -> "Recording":
        return Recording.load(dir_path)


class Recording:
    """Reader over a saved trajectory (NPZ + JSON header)."""

    def __init__(self, header: dict, arrays: Dict[str, np.ndarray]):
        self.header = header
        self.a = arrays

    @classmethod
    def load(cls, dir_path: str) -> "Recording":
        with open(os.path.join(dir_path, "header.json")) as f:
            header = json.load(f)
        npz = np.load(os.path.join(dir_path, "traj.npz"), allow_pickle=False)
        arrays = {k: npz[k] for k in npz.files}
        return cls(header, arrays)

    # ---- convenience accessors ----

    @property
    def iter_count(self) -> int:
        return int(len(self.a["iteration"]))

    @property
    def n(self) -> int:
        return int(self.header.get("n", self.a["lam_all"].shape[1]))

    @property
    def lambda_trajectory(self) -> np.ndarray:
        """The dual schedule {lambda_0 .. lambda_{T-1}} the oracle replays, (T, n)."""
        return self.a["lam_all"]

    @property
    def rmp_obj(self) -> np.ndarray:
        return self.a["rmp_obj"]

    def lam(self, ell: int) -> np.ndarray:
        return self.a["lam_all"][ell]

    def pool(self, ell: int):
        """(incidence (P,n) int8, cost (P,), y (P,)) before iteration ell's adds."""
        lo, hi = int(self.a["pool_ptr"][ell]), int(self.a["pool_ptr"][ell + 1])
        return (self.a["pool_incidence_flat"][lo:hi],
                self.a["pool_cost_flat"][lo:hi],
                self.a["pool_y_flat"][lo:hi])

    def added(self, ell: int):
        """(incidence (A,n) int8, cost (A,), reduced_cost (A,)) added at iteration ell."""
        lo, hi = int(self.a["added_ptr"][ell]), int(self.a["added_ptr"][ell + 1])
        return (self.a["added_incidence_flat"][lo:hi],
                self.a["added_cost_flat"][lo:hi],
                self.a["added_rc_flat"][lo:hi])

    @property
    def demand(self) -> np.ndarray:
        return self.a["demand"]

    @property
    def coords(self) -> np.ndarray:
        return self.a["coords"]

    @property
    def capacity(self) -> float:
        return float(self.header["capacity"])


# ----------------------------- helpers -----------------------------

def _csr(rows, inc_name, c_name, third_attr, *, n, prefix, third_name=None):
    """Pack a ragged list of (incidence, cost, third) blocks into CSR arrays."""
    third_name = third_name or third_attr
    inc_blocks, c_blocks, t_blocks, ptr = [], [], [], [0]
    for r in rows:
        inc = getattr(r, inc_name)
        if inc is None or len(inc) == 0:
            ptr.append(ptr[-1])
            continue
        inc = np.asarray(inc, dtype=np.int8).reshape(-1, n)
        inc_blocks.append(inc)
        c_blocks.append(np.asarray(getattr(r, c_name), dtype=np.float64).reshape(-1))
        t_blocks.append(np.asarray(getattr(r, third_attr), dtype=np.float64).reshape(-1))
        ptr.append(ptr[-1] + inc.shape[0])

    inc_flat = (np.concatenate(inc_blocks, axis=0) if inc_blocks
                else np.zeros((0, n), dtype=np.int8))
    c_flat = np.concatenate(c_blocks) if c_blocks else np.zeros((0,), dtype=np.float64)
    t_flat = np.concatenate(t_blocks) if t_blocks else np.zeros((0,), dtype=np.float64)
    return {
        f"{prefix}_incidence_flat": inc_flat,
        f"{prefix}_cost_flat": c_flat,
        f"{third_name}_flat": t_flat,
        f"{prefix}_ptr": np.asarray(ptr, dtype=np.int64),
    }


def _or_zeros(x, n):
    return np.asarray(x, dtype=np.float64) if x is not None else np.zeros(n)


def _to_float(x):
    return None if x is None else float(x)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")
