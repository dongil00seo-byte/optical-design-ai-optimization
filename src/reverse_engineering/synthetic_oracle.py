"""Synthetic Black-Box CODE V Oracle for System Identification Validation.

Before applying `DampingIdentifier` to opaque proprietary CODE V COM logs, we
validate inverse recovery accuracy against black-box oracles with hidden:
- Per-variable-group damping weights (e.g., heavier damping on thicknesses and
  high-order even aspheres A8/A10 than curvatures),
- Adaptive damping schedule (decrease/increase factors),
- Step-halving line search (alpha in {1.0, 0.5, 0.25}),
- Active-set inequality boundary collisions,
- Optional realistic numerical printout noise.

`DampingIdentifier` never reads `metadata["oracle_ground_truth"]`; ground truth
is stored solely for quantitative recovery error benchmarking in tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    evaluate_constraints,
    evaluate_merit,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.optimizer.codev_dls_repro import (
    _compute_variable_scales,
    _constraint_l1_violation,
    solve_kkt_dls_step,
)
from .trajectory_schema import (
    TrajectoryDataset,
    TrajectoryStep,
    constraint_spec_to_dict,
)


def variable_group_of(kind: str) -> str:
    """Map a VariableMeta.kind string to a canonical optical parameter group."""
    if kind == "curvature":
        return "curvature"
    if kind == "thickness":
        return "thickness"
    if kind == "conic":
        return "conic"
    if kind.startswith("asphere_A"):
        order = int(kind.split("A", 1)[1])
        return "asphere_low" if order <= 6 else "asphere_high"
    return "other"


@dataclass
class OracleGroundTruth:
    """Hidden proprietary-like optimizer law used by SyntheticCodeVOracle."""

    lambda_init: float = 0.05
    lambda_decrease_factor: float = 0.45
    lambda_increase_factor: float = 4.0
    lambda_min: float = 1e-7
    lambda_max: float = 1e6
    group_damping_weights: dict[str, float] = field(
        default_factory=lambda: {
            "curvature": 1.0,
            "thickness": 2.5,
            "conic": 2.0,
            "asphere_low": 4.0,
            "asphere_high": 9.0,
        }
    )
    backtrack_alphas: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    max_scaled_step: float = 3.0
    measurement_noise_rel: float = 0.0
    seed: int = 123


class SyntheticCodeVOracle:
    """Simulates a black-box CODE V `AUT; MXC 1; GO` trajectory with hidden law."""

    def __init__(
        self,
        truth: OracleGroundTruth | None = None,
        n_rings: int = 3,
        n_arms: int = 6,
    ):
        self.truth = truth or OracleGroundTruth()
        self.n_rings = n_rings
        self.n_arms = n_arms

    def _group_weight_vector(self, lens: LensSystem) -> np.ndarray:
        weights = []
        for m in lens.variable_metadata():
            grp = variable_group_of(m.kind)
            weights.append(float(self.truth.group_damping_weights.get(grp, 1.0)))
        return np.asarray(weights, dtype=np.float64)

    def record_trajectory(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
        max_cycles: int = 18,
    ) -> TrajectoryDataset:
        """Execute hidden KKT-DLS law and export a standard `TrajectoryDataset`."""
        gt = self.truth
        rng = np.random.default_rng(gt.seed)
        cur_lens = lens.clone()
        initial_seq = cur_lens.to_seq_string()
        meta = cur_lens.variable_metadata()
        x = cur_lens.get_variable_vector()
        w_vec = self._group_weight_vector(cur_lens)

        lam = float(gt.lambda_init)
        working_ineq: set[int] = set()
        steps: list[TrajectoryStep] = []
        true_lambdas: list[float] = []
        true_alphas: list[float] = []
        true_active_sets: list[list[str]] = []

        m_eval = evaluate_merit(cur_lens, n_rings=self.n_rings, n_arms=self.n_arms, with_grad=True)
        c_eval = (
            evaluate_constraints(cur_lens, constraint_spec, with_grad=True, trace=m_eval.trace)
            if constraint_spec is not None
            else None
        )

        for cycle in range(1, max_cycles + 1):
            f = m_eval.residuals
            J = m_eval.jacobian
            C = c_eval.jacobian if c_eval is not None else None
            base_scales = _compute_variable_scales(cur_lens, J, C, scale_floor=1e-8)
            # Effective scales incorporate hidden group damping weights:
            # S_eff = S / sqrt(w)  =>  ||S_eff^{-1} dx||^2 = sum_j w_j * ||J_j||^2 * dx_j^2
            eff_scales = base_scales / np.sqrt(w_vec)

            eq_idx = [i for i, k in enumerate(c_eval.kinds) if k == "eq"] if c_eval is not None else []
            ineq_idx = [i for i, k in enumerate(c_eval.kinds) if k == "ineq"] if c_eval is not None else []

            if c_eval is not None:
                for i in ineq_idx:
                    if c_eval.values[i] > 1e-7:
                        working_ineq.add(i)

            # Active-set resolution under hidden law
            dx = np.zeros_like(x)
            mu = np.zeros(0, dtype=np.float64)
            active_idx: list[int] = []
            for _ in range(6):
                active_idx = eq_idx + sorted(working_ineq)
                if active_idx and c_eval is not None:
                    c_act = c_eval.values[active_idx]
                    C_act = c_eval.jacobian[active_idx, :]
                else:
                    c_act = np.zeros((0,), dtype=np.float64)
                    C_act = np.zeros((0, len(x)), dtype=np.float64)

                dx, mu, _ = solve_kkt_dls_step(
                    f=f,
                    J=J,
                    c_active=c_act,
                    C_active=C_act,
                    lam=lam,
                    col_scales=eff_scales,
                    max_scaled_step=gt.max_scaled_step,
                )

                if c_eval is None:
                    break
                # Add violated predicted inequality
                added = False
                for i in ineq_idx:
                    if i not in working_ineq:
                        if float(c_eval.values[i] + c_eval.jacobian[i, :] @ dx) > 1e-7:
                            working_ineq.add(i)
                            added = True
                            break
                if added:
                    continue
                # Drop negative multiplier inactive inequality
                dropped = False
                for pos, gi in enumerate(active_idx[len(eq_idx):], start=len(eq_idx)):
                    if mu[pos] < -1e-9 and c_eval.values[gi] <= 1e-6:
                        working_ineq.remove(gi)
                        dropped = True
                        break
                if not dropped:
                    break

            cur_viol = _constraint_l1_violation(c_eval) if c_eval is not None else 0.0
            max_mu = float(np.max(np.abs(mu))) if len(mu) > 0 else 0.0
            rho = max(2.5 * max_mu, 1.0 if cur_viol > 1e-2 else 1e-3)
            base_score = m_eval.merit + rho * cur_viol

            accepted = False
            alpha_used = 1.0
            x_next = x
            m_next = m_eval
            c_next = c_eval

            for alpha in gt.backtrack_alphas:
                x_try = x + alpha * dx
                lens_try = cur_lens.with_variables(x_try)
                m_try = evaluate_merit(
                    lens_try, n_rings=self.n_rings, n_arms=self.n_arms, with_grad=False
                )
                if m_try.valid_ray_ratio < 1.0 or not np.isfinite(m_try.merit):
                    continue
                c_try = (
                    evaluate_constraints(lens_try, constraint_spec, with_grad=False, trace=m_try.trace)
                    if constraint_spec is not None
                    else None
                )
                viol_try = _constraint_l1_violation(c_try) if c_try is not None else 0.0
                if (m_try.merit + rho * viol_try) < base_score or (
                    cur_viol > 1e-5 and viol_try < 0.85 * cur_viol
                ):
                    accepted = True
                    alpha_used = float(alpha)
                    x_next = x_try
                    break

            if not accepted:
                lam = min(lam * gt.lambda_increase_factor, gt.lambda_max)
                continue

            dx_obs = x_next - x
            if gt.measurement_noise_rel > 0.0:
                noise = rng.normal(scale=gt.measurement_noise_rel * np.maximum(np.abs(dx_obs), 1e-12))
                dx_obs = dx_obs + noise
                x_next = x + dx_obs

            next_lens = cur_lens.with_variables(x_next)
            m_next = evaluate_merit(
                next_lens, n_rings=self.n_rings, n_arms=self.n_arms, with_grad=True
            )
            c_next = (
                evaluate_constraints(next_lens, constraint_spec, with_grad=True, trace=m_next.trace)
                if constraint_spec is not None
                else None
            )

            act_names = [c_eval.names[i] for i in active_idx] if c_eval is not None else []
            efl_after = float(m_next.trace.paraxial.efl.val)

            steps.append(
                TrajectoryStep(
                    cycle=cycle,
                    x=x.tolist(),
                    delta_x=dx_obs.tolist(),
                    merit_before=float(m_eval.merit),
                    merit_after=float(m_next.merit),
                    efl_after=efl_after,
                )
            )
            true_lambdas.append(float(lam))
            true_alphas.append(alpha_used)
            true_active_sets.append(act_names)

            # Update adaptive damping schedule
            if alpha_used == 1.0 and m_next.merit < m_eval.merit:
                lam = max(lam * gt.lambda_decrease_factor, gt.lambda_min)
            else:
                lam = min(lam * gt.lambda_increase_factor, gt.lambda_max)

            x = x_next
            cur_lens = next_lens
            m_eval = m_next
            c_eval = c_next

            if float(np.linalg.norm(dx_obs)) < 1e-10:
                break

        return TrajectoryDataset(
            lens_name=lens.name,
            source="synthetic_oracle",
            initial_seq=initial_seq,
            variable_names=[m.name for m in meta],
            variable_kinds=[m.kind for m in meta],
            constraint_spec=constraint_spec_to_dict(constraint_spec),
            steps=steps,
            metadata={
                "n_rings": self.n_rings,
                "n_arms": self.n_arms,
                "oracle_ground_truth": {
                    "config": asdict(gt),
                    "true_lambdas": true_lambdas,
                    "true_alphas": true_alphas,
                    "true_active_sets": true_active_sets,
                },
            },
        )


def _detuned_cooke() -> LensSystem:
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def generate_reference_trajectories(out_dir: str | Path = "data/trajectories") -> dict[str, Path]:
    """Generate 3 controlled black-box probing datasets for offline PC/Mobile research."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Regime A: Equality-only Cooke Triplet (EFL = 50.0)
    oracle_a = SyntheticCodeVOracle(
        OracleGroundTruth(
            lambda_init=0.04,
            group_damping_weights={"curvature": 1.0, "thickness": 2.0},
            measurement_noise_rel=1e-5,
            seed=101,
        )
    )
    ds_a = oracle_a.record_trajectory(
        _detuned_cooke(), ConstraintSpec(efl_target=50.0), max_cycles=15
    )
    paths["cooke_eq_only"] = ds_a.save_json(out / "cooke_triplet_eq_only.json")

    # Regime B: Active-set inequality collision Cooke Triplet
    oracle_b = SyntheticCodeVOracle(
        OracleGroundTruth(
            lambda_init=0.05,
            group_damping_weights={"curvature": 1.0, "thickness": 2.5},
            measurement_noise_rel=1e-5,
            seed=202,
        )
    )
    ds_b = oracle_b.record_trajectory(
        _detuned_cooke(),
        ConstraintSpec(
            efl_target=50.0,
            ttl_max=65.0,
            bfl_min=35.0,
            ct_min_glass=0.8,
            ct_max_glass=6.0,
            ct_min_air=0.5,
            et_min_glass=0.4,
            et_min_air=0.2,
            max_distortion_pct=2.0,
            max_cra_deg=25.0,
        ),
        max_cycles=18,
    )
    paths["cooke_active_set"] = ds_b.save_json(out / "cooke_triplet_active_set.json")

    # Regime C: Mobile 6P 10th-Order Even-Asphere multi-scale damping
    oracle_c = SyntheticCodeVOracle(
        OracleGroundTruth(
            lambda_init=0.15,
            group_damping_weights={
                "curvature": 1.0,
                "thickness": 2.5,
                "conic": 2.0,
                "asphere_low": 4.0,
                "asphere_high": 9.0,
            },
            max_scaled_step=2.0,
            measurement_noise_rel=1e-5,
            seed=303,
        )
    )
    ds_c = oracle_c.record_trajectory(
        make_mobile_6p_asphere(),
        ConstraintSpec(
            efl_target=4.5,
            ttl_max=6.0,
            bfl_min=0.5,
            ct_min_glass=0.25,
            ct_max_glass=1.2,
            ct_min_air=0.08,
            et_min_glass=0.15,
            et_min_air=0.05,
            max_cra_deg=35.0,
        ),
        max_cycles=15,
    )
    paths["mobile_6p_asphere"] = ds_c.save_json(out / "mobile_6p_asphere_multiscale.json")

    return paths
