"""Phase 3+: CODE V & Open-Source Reverse Engineering / System Identification.

Platform isolation:
- `codev_trajectory_logger.py`: Windows CODE V COM interface (lazy `win32com`
  import so cross-platform imports remain safe on Linux/Mobile sandboxes).
- `optiland_trajectory_logger.py`: Cross-platform Optiland 0.7+ native KKT-DLS
  & SciPy TRF trajectory loggers with lazy `optiland` import and white-box
  ground-truth instrumentation.
- `trajectory_schema.py`, `synthetic_oracle.py`, `damping_identifier.py`:
  100% cross-platform float64 System Identification modules (including
  Additive vs. Multiplicative vs. Group-Weighted damping classification and
  KKT Nullspace-Projected NNLS Inverse Merit Weight Recovery).
"""

from .trajectory_schema import (
    TrajectoryStep,
    TrajectoryDataset,
    constraint_spec_to_dict,
    constraint_spec_from_dict,
)
from .synthetic_oracle import (
    OracleGroundTruth,
    SyntheticCodeVOracle,
    generate_reference_trajectories,
)
from .damping_identifier import (
    StepIdentification,
    GroupScalingResult,
    DampingStructureResult,
    MeritWeightRecoveryResult,
    WhiteBoxComparisonResult,
    IdentificationReport,
    DampingIdentifier,
    build_residual_group_masks,
    expand_group_weights_to_residuals,
    compare_with_whitebox,
)
from .codev_trajectory_logger import (
    CodeVLoggerConfig,
    CodeVTrajectoryLogger,
)
from .optiland_trajectory_logger import (
    OptilandDLSConfig,
    OptilandDLSLogger,
    OptilandLensEvaluator,
    SciPyTRFConfig,
    SciPyTRFLogger,
    SolverRunSummary,
    is_optiland_available,
    run_optiland_native_optic_cooke,
)

__all__ = [
    "TrajectoryStep",
    "TrajectoryDataset",
    "constraint_spec_to_dict",
    "constraint_spec_from_dict",
    "OracleGroundTruth",
    "SyntheticCodeVOracle",
    "generate_reference_trajectories",
    "StepIdentification",
    "GroupScalingResult",
    "DampingStructureResult",
    "MeritWeightRecoveryResult",
    "WhiteBoxComparisonResult",
    "IdentificationReport",
    "DampingIdentifier",
    "build_residual_group_masks",
    "expand_group_weights_to_residuals",
    "compare_with_whitebox",
    "CodeVLoggerConfig",
    "CodeVTrajectoryLogger",
    "OptilandDLSConfig",
    "OptilandDLSLogger",
    "OptilandLensEvaluator",
    "SciPyTRFConfig",
    "SciPyTRFLogger",
    "SolverRunSummary",
    "is_optiland_available",
    "run_optiland_native_optic_cooke",
]
