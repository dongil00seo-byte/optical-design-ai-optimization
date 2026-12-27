"""Phase 2: CODE V-Style Constrained KKT-DLS Optimizer & Global Escape Engine.

Implements:
- `CodeVDLSOptimizer`: Scaled SVD Range-Nullspace KKT-DLS with Exact Lagrange
  Multipliers, Active-Set inequality control, Adaptive Multiplicative Damping,
  and CODE V IMP-style step optimization.
- `GlobalEscapeOptimizer`: Isshiki Escape Function + KKT-DLS multi-basin search.
- `optimize_penalty_adam`, `optimize_penalty_lbfgs`: Baselines for benchmarking.
"""

from .codev_dls_repro import (
    DLSConfig,
    IterationLog,
    OptimizationResult,
    CodeVDLSOptimizer,
    solve_kkt_dls_step,
)
from .global_escape import (
    EscapeConfig,
    GlobalSolution,
    GlobalEscapeResult,
    GlobalEscapeOptimizer,
)
from .baselines import (
    BaselineResult,
    optimize_penalty_adam,
    optimize_penalty_lbfgs,
)

__all__ = [
    "DLSConfig",
    "IterationLog",
    "OptimizationResult",
    "CodeVDLSOptimizer",
    "solve_kkt_dls_step",
    "EscapeConfig",
    "GlobalSolution",
    "GlobalEscapeResult",
    "GlobalEscapeOptimizer",
    "BaselineResult",
    "optimize_penalty_adam",
    "optimize_penalty_lbfgs",
]
