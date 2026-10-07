"""Minimal route representation used by the master and pricing problems."""

from dataclasses import dataclass
from typing import List


@dataclass
class Route:
    """A CVRP route.

    nodes: 0-based node sequence ``[0, c1, c2, ..., n+1]`` where 0 is the start
           depot and ``n+1`` is the (split) end depot.
    cost:  true travel cost (sum of arc distances), used as the master objective
           coefficient. This is NOT the reduced cost.
    """

    nodes: List[int]
    cost: float

    def customers(self, n: int) -> List[int]:
        """Interior customer nodes (1..n), in visiting order."""
        return [v for v in self.nodes if 1 <= v <= n]

    def visit_vector(self, n: int) -> List[int]:
        """0/1 incidence vector over customers 1..n (entry k -> customer k+1)."""
        served = set(self.customers(n))
        return [1 if (i + 1) in served else 0 for i in range(n)]

    def key(self):
        """Hashable identity for de-duplicating columns."""
        return tuple(self.nodes)
