"""Minimal CVRP column-generation solver.

Restricted master problem: Python + Gurobi (set covering).
Pricing problem (ESPPRC): Julia labeling (see ../julia_src).
"""

from .instance import CVRPInstance, read_instance
from .route import Route
from .master import MasterProblem
from .pricing import PricingProblem
from .solver import ColumnGeneration, CGResult, PROPOSAL_SCHEDULES

__all__ = [
    "CVRPInstance",
    "read_instance",
    "Route",
    "MasterProblem",
    "PricingProblem",
    "ColumnGeneration",
    "CGResult",
    "PROPOSAL_SCHEDULES",
]
