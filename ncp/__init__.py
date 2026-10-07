"""Neural Certificate Pricing (NCP) validation harness for CVRP column generation.

This package is additive on top of the `cvrp_cg` backbone: it adds instrumentation
(Stage 0), dual-correction strategies (Stages 1-3), and an evaluation harness. The
Julia ESPPRC pricer and the Gurobi master are untouched; corrections only change the
dual vector handed to pricing, and convergence is always certified by exact pricing
at the true RMP dual (Design A).
"""

from .recorder import CGState, TrajectoryRecorder, Recording

__all__ = ["CGState", "TrajectoryRecorder", "Recording"]
