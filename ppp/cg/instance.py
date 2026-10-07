"""Read a TSPLIB/Uchoa-style CVRP instance (.vrp) into a small data object."""

import os
import re
from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class CVRPInstance:
    name: str
    num_customers: int          # n, excluding the depot
    capacity: float
    coords: np.ndarray          # shape (n+1, 2): row 0 is the depot, 1..n customers
    demand: np.ndarray          # shape (n+1,): demand[0] == 0 for the depot
    distance: np.ndarray        # shape (n+1, n+1): EUC_2D, integer-rounded
    fleet_hint: int             # the 'k' in the file name (descriptive only; NOT a hard cap)
    node_ids: np.ndarray        # shape (n+1,): original ids from the .vrp (index 0 = depot)


def read_instance(path: str) -> CVRPInstance:
    with open(path) as f:
        text = f.read()

    name = "instance"
    capacity = None
    edge_type = "EUC_2D"
    m = re.search(r"NAME\s*:\s*(\S+)", text)
    if m:
        name = m.group(1)
    m = re.search(r"CAPACITY\s*:\s*(\d+)", text)
    if m:
        capacity = int(m.group(1))
    m = re.search(r"EDGE_WEIGHT_TYPE\s*:\s*(\S+)", text)
    if m:
        edge_type = m.group(1)

    # 'k' in the name is the best-known vehicle count, not a constraint. Parse it
    # defensively; fall back to 0 when the name has no trailing k<number>.
    fleet_hint = 0
    m = re.search(r"[-_]k(\d+)", name)
    if m:
        fleet_hint = int(m.group(1))

    coords = _parse_section(text, "NODE_COORD_SECTION", cols=3)  # id x y
    demand_rows = _parse_section(text, "DEMAND_SECTION", cols=2)  # id demand

    xy = np.array([[r[1], r[2]] for r in coords], dtype=float)
    node_ids = np.array([int(r[0]) for r in coords], dtype=int)
    demand = np.array([r[1] for r in demand_rows], dtype=float)

    if capacity is None:
        raise ValueError(f"CAPACITY not found in {path}")
    if len(xy) != len(demand):
        raise ValueError("NODE_COORD_SECTION and DEMAND_SECTION length mismatch")

    distance = cdist(xy, xy, metric="euclidean")
    if edge_type.upper() == "EUC_2D":
        # TSPLIB EUC_2D rounds each arc to the nearest integer; without this the
        # objective is not the standard CVRP cost and is incomparable to known optima.
        distance = np.rint(distance)

    return CVRPInstance(
        name=os.path.splitext(os.path.basename(path))[0],
        num_customers=len(xy) - 1,
        capacity=float(capacity),
        coords=xy,
        demand=demand,
        distance=distance,
        fleet_hint=fleet_hint,
        node_ids=node_ids,
    )


def _parse_section(text: str, header: str, cols: int) -> List[List[float]]:
    """Extract numeric rows of a named TSPLIB section."""
    rows: List[List[float]] = []
    capturing = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(header):
            capturing = True
            continue
        if capturing:
            # Stop at the next section header or the EOF marker.
            if re.match(r"^[A-Z_]+(\s*:|\s*$)", stripped) or stripped == "EOF":
                break
            parts = stripped.split()
            if len(parts) < cols:
                continue
            rows.append([float(p) for p in parts[:cols]])
    return rows
