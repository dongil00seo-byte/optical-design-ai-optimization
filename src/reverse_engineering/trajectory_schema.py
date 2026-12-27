"""Standardized JSON schema for CODE V & Synthetic Optimization Trajectories.

Stores the exact `.seq` initial prescription alongside per-cycle states `x_t`
and observed steps `delta_x_t = x_{t+1} - x_t`, enabling Windows CODE V PCs to
record live `AUT; MXC 1; GO` logs and push them to GitHub for offline reverse
engineering and ML training on Mobile Antigravity cloud sandboxes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np

from src.raytracer import ConstraintSpec, LensSystem


def constraint_spec_to_dict(spec: ConstraintSpec | None) -> dict[str, Any]:
    if spec is None:
        return {}
    return {k: v for k, v in asdict(spec).items() if v is not None}


def constraint_spec_from_dict(data: dict[str, Any] | None) -> ConstraintSpec | None:
    if not data:
        return None
    return ConstraintSpec(**data)


@dataclass
class TrajectoryStep:
    """Single optimization cycle `(x_t -> x_{t+1})` observed from an optimizer."""

    cycle: int
    x: list[float]                              # State BEFORE cycle `t`
    delta_x: list[float]                        # Observed step `x_{t+1} - x_t`
    merit_before: float | None = None
    merit_after: float | None = None
    efl_after: float | None = None
    active_constraints_reported: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def x_array(self) -> np.ndarray:
        return np.asarray(self.x, dtype=np.float64)

    @property
    def delta_x_array(self) -> np.ndarray:
        return np.asarray(self.delta_x, dtype=np.float64)


@dataclass
class TrajectoryDataset:
    """Complete self-contained optimization trajectory for System Identification."""

    lens_name: str
    source: str                                 # "codev_com" | "synthetic_oracle" | "kkt_dls"
    initial_seq: str                            # CODE V .seq string for exact reconstruction
    variable_names: list[str]
    variable_kinds: list[str]
    constraint_spec: dict[str, Any] = field(default_factory=dict)
    steps: list[TrajectoryStep] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "1.0.0"

    def reconstruct_initial_lens(self) -> LensSystem:
        return LensSystem.from_seq_string(self.initial_seq, default_name=self.lens_name)

    def reconstruct_constraint_spec(self) -> ConstraintSpec | None:
        return constraint_spec_from_dict(self.constraint_spec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "lens_name": self.lens_name,
            "source": self.source,
            "initial_seq": self.initial_seq,
            "variable_names": list(self.variable_names),
            "variable_kinds": list(self.variable_kinds),
            "constraint_spec": dict(self.constraint_spec),
            "metadata": dict(self.metadata),
            "steps": [asdict(s) for s in self.steps],
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryDataset":
        steps = [TrajectoryStep(**s) for s in data.get("steps", [])]
        return cls(
            schema_version=data.get("schema_version", "1.0.0"),
            lens_name=data["lens_name"],
            source=data.get("source", "unknown"),
            initial_seq=data["initial_seq"],
            variable_names=list(data.get("variable_names", [])),
            variable_kinds=list(data.get("variable_kinds", [])),
            constraint_spec=dict(data.get("constraint_spec", {})),
            steps=steps,
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "TrajectoryDataset":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
