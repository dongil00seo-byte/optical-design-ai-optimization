"""Phase 3: CODE V Reverse Engineering & Black-Box System Identification.

Platform isolation:
- `codev_trajectory_logger.py`: Windows CODE V COM interface (lazy `win32com`
  import so cross-platform imports remain safe on Linux/Mobile sandboxes).
- `trajectory_schema.py`, `synthetic_oracle.py`, `damping_identifier.py`:
  100% cross-platform float64 System Identification modules.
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
    IdentificationReport,
    DampingIdentifier,
)
from .codev_trajectory_logger import (
    CodeVLoggerConfig,
    CodeVTrajectoryLogger,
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
    "IdentificationReport",
    "DampingIdentifier",
    "CodeVLoggerConfig",
    "CodeVTrajectoryLogger",
]
