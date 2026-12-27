"""Phase 1: Differentiable Sequential Optical Engine (float64).

Provides:
- Exact vectorized Forward-Mode AD (`DualArray`) with Implicit Function Theorem
  support for high-order even-asphere ray-surface intersections.
- CODE V `.seq` lens file parser / writer and standard optical benchmarks.
- Differentiable paraxial optics (EFL, BFL, EPP, TTL) and exact 3D ray tracer.
- CODE V-style TRA/OPD merit function and physical constraint Jacobians.
"""

from .autodiff import DualArray, pytorch_available
from .lens_system import Surface, LensSystem, glass_index, parse_codev_glass
from .presets import (
    make_singlet,
    make_achromatic_doublet,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from .diff_raytracer import (
    ParaxialResult,
    RayTraceResult,
    compute_paraxial,
    sample_pupil_grid,
    trace_system,
    surface_sag,
)
from .merit_function import (
    ConstraintSpec,
    MeritEvaluation,
    ConstraintEvaluation,
    evaluate_merit,
    evaluate_constraints,
)

__all__ = [
    "DualArray",
    "pytorch_available",
    "Surface",
    "LensSystem",
    "glass_index",
    "parse_codev_glass",
    "make_singlet",
    "make_achromatic_doublet",
    "make_cooke_triplet",
    "make_mobile_6p_asphere",
    "ParaxialResult",
    "RayTraceResult",
    "compute_paraxial",
    "sample_pupil_grid",
    "trace_system",
    "surface_sag",
    "ConstraintSpec",
    "MeritEvaluation",
    "ConstraintEvaluation",
    "evaluate_merit",
    "evaluate_constraints",
]
