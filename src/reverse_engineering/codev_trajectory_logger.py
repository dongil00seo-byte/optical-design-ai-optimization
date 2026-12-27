"""Windows CODE V COM 1-Cycle Step Probing Logger (`AUT; MXC 1; GO`).

Platform isolation notice:
- `win32com.client` is imported lazily inside `connect()` so this module can be
  safely imported and unit-tested (including `.seq` & `AUT` command generation)
  on Linux / Mobile Antigravity cloud sandboxes without Windows COM.
- On a Windows PC with a valid CODE V license, run:
      python -m src.reverse_engineering.codev_trajectory_logger --preset cooke --cycles 20
  to collect real CODE V `MXC 1` trajectories into `data/trajectories/` and push
  them to GitHub for offline reverse engineering in `damping_identifier.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import tempfile
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    make_cooke_triplet,
    make_mobile_6p_asphere,
    make_singlet,
)
from src.raytracer.lens_system import ASP_ORDER_TO_CODEV
from .trajectory_schema import (
    TrajectoryDataset,
    TrajectoryStep,
    constraint_spec_to_dict,
)


@dataclass
class CodeVLoggerConfig:
    """Settings for CODE V COM 1-cycle trajectory probing."""

    prog_id: str = "CodeV.Application"
    max_cycles: int = 20
    error_function: str = "TRA"        # "TRA" (default transverse ray) or "WFR" (wavefront)
    step_optimization: bool = True     # CODE V IMP (Step Optimization)
    damping_mode: str = "AUTO"         # "AUTO" or explicit numeric string e.g. "0.01"
    min_step_norm: float = 1e-12       # Stop early if CODE V stops moving


def build_codev_aut_commands(
    spec: ConstraintSpec | None,
    config: CodeVLoggerConfig,
) -> list[str]:
    """Generate official CODE V `AUT; MXC 1; ... GO` macro commands.

    Maps our cross-platform `ConstraintSpec` cleanly onto CODE V built-in
    specific and general constraints.
    """
    cmds = [
        "AUT",
        "  MXC 1",
        f"  IMP {'YES' if config.step_optimization else 'NO'}",
    ]
    if config.error_function.upper() == "WFR":
        cmds.append("  WFR")
    if config.damping_mode.upper() != "AUTO":
        cmds.append(f"  DMP {config.damping_mode}")

    if spec is not None:
        if spec.efl_target is not None:
            cmds.append(f"  EFL = {spec.efl_target:.8g}")
        if spec.bfl_target is not None:
            cmds.append(f"  BFL = {spec.bfl_target:.8g}")
        if spec.ttl_target is not None:
            cmds.append(f"  OAL S1..I = {spec.ttl_target:.8g}")
        if spec.ttl_max is not None:
            cmds.append(f"  OAL S1..I < {spec.ttl_max:.8g}")
        if spec.bfl_min is not None:
            cmds.append(f"  BFL > {spec.bfl_min:.8g}")
        if spec.ct_min_glass is not None:
            cmds.append(f"  MNT {spec.ct_min_glass:.8g}")
        if spec.ct_max_glass is not None:
            cmds.append(f"  MXT {spec.ct_max_glass:.8g}")
        if spec.ct_min_air is not None:
            cmds.append(f"  MNA {spec.ct_min_air:.8g}")
        if spec.et_min_glass is not None:
            cmds.append(f"  MNE {spec.et_min_glass:.8g}")
        if spec.et_min_air is not None:
            cmds.append(f"  MAE {spec.et_min_air:.8g}")
        if spec.max_distortion_pct is not None:
            cmds.append(f"  DIS < {spec.max_distortion_pct:.8g}")

    cmds.append("GO")
    return cmds


def parse_codev_merit_from_output(output_text: str) -> float | None:
    """Extract the final CODE V error function value from `AUT` console text."""
    patterns = [
        r"FINAL\s+ERROR\s+FUNCTION\s*[:=]?\s*([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)",
        r"ERR\.?\s*F\.?\s*[:=]?\s*([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)",
        r"CYCLE\s+\d+\s+([+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)",
    ]
    for pat in patterns:
        matches = re.findall(pat, output_text, flags=re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1])
            except ValueError:
                continue
    return None


class CodeVTrajectoryLogger:
    """Connects to CODE V via COM and probes optimization trajectories 1 cycle at a time."""

    def __init__(self, config: CodeVLoggerConfig | None = None):
        self.config = config or CodeVLoggerConfig()
        self.cv = None

    def connect(self) -> None:
        """Attach to CODE V COM server (Windows only)."""
        try:
            import win32com.client  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pywin32 / Windows COM is required for live CODE V probing. "
                "Use SyntheticCodeVOracle or pre-recorded JSON files in `data/trajectories/` "
                "when running on Linux or Mobile Antigravity."
            ) from exc

        self.cv = win32com.client.Dispatch(self.config.prog_id)
        self.cv.StartCodeV()

    def close(self) -> None:
        if self.cv is not None:
            try:
                self.cv.StopCodeV()
            except Exception:
                pass
            self.cv = None

    def _eval_expr(self, expr: str) -> float:
        """Evaluate a CODE V Macro-PLUS database expression and return float64."""
        if self.cv is None:
            raise RuntimeError("Not connected to CODE V.")
        raw = self.cv.EvaluateExpression(expr)
        return float(raw)

    def read_variable_vector(self, lens: LensSystem) -> np.ndarray:
        """Query exact float64 design variable values from CODE V database."""
        vals: list[float] = []
        for m in lens.variable_metadata():
            s_num = m.surface_idx + 1
            if m.kind == "curvature":
                vals.append(self._eval_expr(f"(CUY S{s_num})"))
            elif m.kind == "thickness":
                vals.append(self._eval_expr(f"(THI S{s_num})"))
            elif m.kind == "conic":
                vals.append(self._eval_expr(f"(K S{s_num})"))
            elif m.kind.startswith("asphere_A") and m.order is not None:
                letter = ASP_ORDER_TO_CODEV[m.order]
                vals.append(self._eval_expr(f"({letter} S{s_num})"))
            else:
                raise ValueError(f"Unsupported variable kind for CODE V query: {m.kind}")
        return np.asarray(vals, dtype=np.float64)

    def record_trajectory(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
        extra_aut_cmds: list[str] | None = None,
    ) -> TrajectoryDataset:
        """Load `lens` into CODE V and execute `AUT; MXC 1; GO` step-by-step."""
        if self.cv is None:
            raise RuntimeError("Call connect() before record_trajectory().")

        seq_text = lens.to_seq_string()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".seq", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(seq_text)
            tmp_path = Path(tmp.name)

        try:
            self.cv.Command(f'IN "{tmp_path}"')
            aut_cmds = build_codev_aut_commands(constraint_spec, self.config)
            if extra_aut_cmds:
                # Insert extra commands right before final `GO`
                aut_cmds = aut_cmds[:-1] + list(extra_aut_cmds) + [aut_cmds[-1]]
            aut_block = "; ".join(aut_cmds)

            meta = lens.variable_metadata()
            steps: list[TrajectoryStep] = []
            x_cur = self.read_variable_vector(lens)

            for cycle in range(1, self.config.max_cycles + 1):
                out_text = str(self.cv.Command(aut_block) or "")
                x_next = self.read_variable_vector(lens)
                dx = x_next - x_cur
                efl_after = self._eval_expr("(EFL)")
                merit_after = parse_codev_merit_from_output(out_text)

                steps.append(
                    TrajectoryStep(
                        cycle=cycle,
                        x=x_cur.tolist(),
                        delta_x=dx.tolist(),
                        merit_after=merit_after,
                        efl_after=efl_after,
                    )
                )
                x_cur = x_next
                if float(np.linalg.norm(dx)) < self.config.min_step_norm:
                    break

            return TrajectoryDataset(
                lens_name=lens.name,
                source="codev_com",
                initial_seq=seq_text,
                variable_names=[m.name for m in meta],
                variable_kinds=[m.kind for m in meta],
                constraint_spec=constraint_spec_to_dict(constraint_spec),
                steps=steps,
                metadata={
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                    "error_function": self.config.error_function,
                    "step_optimization": self.config.step_optimization,
                    "damping_mode": self.config.damping_mode,
                },
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _cli():
    parser = argparse.ArgumentParser(
        description="Record 1-cycle CODE V optimization trajectories via Windows COM."
    )
    parser.add_argument(
        "--preset",
        choices=["singlet", "cooke", "mobile6p"],
        default="cooke",
        help="Built-in benchmark lens preset to probe in CODE V.",
    )
    parser.add_argument("--cycles", type=int, default=20, help="Max 1-cycle probes.")
    parser.add_argument(
        "--out",
        type=str,
        default="data/trajectories/codev_live_probe.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if args.preset == "singlet":
        lens = make_singlet()
        spec = ConstraintSpec(efl_target=50.0)
    elif args.preset == "mobile6p":
        lens = make_mobile_6p_asphere()
        spec = ConstraintSpec(
            efl_target=4.5, ttl_max=6.0, ct_min_glass=0.25, et_min_glass=0.15
        )
    else:
        lens = make_cooke_triplet()
        spec = ConstraintSpec(
            efl_target=50.0, ttl_max=65.0, ct_min_glass=0.8, et_min_glass=0.4
        )

    logger = CodeVTrajectoryLogger(CodeVLoggerConfig(max_cycles=args.cycles))
    logger.connect()
    try:
        ds = logger.record_trajectory(lens, spec)
        saved = ds.save_json(args.out)
        print(f"Saved {len(ds.steps)} CODE V cycles to {saved}")
    finally:
        logger.close()


if __name__ == "__main__":
    _cli()
