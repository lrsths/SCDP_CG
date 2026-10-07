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
        """Master coupling coefficients over customers 1..n (entry k -> customer k+1).

        This COUNTS visits rather than flagging them. For an elementary route the two are
        identical, so nothing changes for the exact pricers. For an ng-route -- which may
        legitimately visit a customer more than once -- the count is the only coefficient
        that makes the master's reduced cost agree with the pricer's: the labeling
        subtracts pi_i once per visit (pricePartitioning folds half of pi into each
        incident arc), so a 0/1 coefficient makes the master value a route HIGHER than the
        pricer does. Left as 0/1, a revisiting route is priced negative, added, and then
        priced negative again forever, and CG stalls at a wrong LP value."""
        counts = [0] * n
        for v in self.customers(n):
            counts[v - 1] += 1
        return counts

    def key(self):
        """Hashable identity for de-duplicating columns."""
        return tuple(self.nodes)
