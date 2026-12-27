"""Cross-Platform Inverse Optimization System Identifier (CODE V Reverse Engineering).

Given ONLY observed optimization trajectories `{(x_t, delta_x_t)}` (from real
CODE V COM `AUT; MXC 1; GO` logs or black-box oracles), identifies:
1. Per-cycle effective damping coefficient `lambda_hat_t`
2. Per-cycle step-size / step-halving factor `alpha_hat_t`
3. Active inequality constraint working set `A_hat_t` & Lagrange multipliers `mu_hat_t`
4. Global variable-group damping weight ratios `w_group` (curvature vs. thickness
   vs. low-order asphere A4/A6 vs. high-order asphere A8/A10+)
5. Empirical damping adaptation law (`lambda_{t+1} / lambda_t` on acceleration
   vs. step-halving cycles)

All operations run in `float64` with zero Windows/COM dependencies, enabling
full reverse engineering analysis on both Windows PC and Mobile Antigravity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from src.raytracer import (
    ConstraintEvaluation,
    ConstraintSpec,
    LensSystem,
    evaluate_constraints,
    evaluate_merit,
)
from src.optimizer.codev_dls_repro import (
    _compute_variable_scales,
    solve_kkt_dls_step,
)
from .synthetic_oracle import variable_group_of
from .trajectory_schema import TrajectoryDataset


@dataclass
class StepIdentification:
    """Identified internal optimizer parameters for one observed cycle."""

    cycle: int
    lambda_hat: float
    alpha_hat: float
    cosine_similarity_scaled: float
    cosine_similarity_raw: float
    relative_step_error: float
    predicted_gain_ratio: float | None
    inferred_active_constraints: list[str]
    estimated_multipliers: dict[str, float]


@dataclass
class GroupScalingResult:
    """Global relative variable-group damping weights (normalized to curvature = 1.0)."""

    weights_by_group: dict[str, float]
    before_mean_rel_error: float
    after_mean_rel_error: float
    before_mean_cosine: float
    after_mean_cosine: float


@dataclass
class IdentificationReport:
    """Complete reverse-engineering report for an observed trajectory dataset."""

    lens_name: str
    source: str
    n_variables: int
    n_steps_analyzed: int
    mean_cosine_scaled: float
    median_cosine_scaled: float
    min_cosine_scaled: float
    mean_cosine_raw: float
    mean_relative_error: float
    step_halving_cycles: int
    estimated_accel_lambda_ratio: float | None
    estimated_brake_lambda_ratio: float | None
    group_scaling: GroupScalingResult
    steps: list[StepIdentification] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p


@dataclass
class _CachedStepPhysics:
    """Precomputed local optical Jacobians at x_t for fast inverse optimization."""

    cycle: int
    x: np.ndarray
    dx_obs: np.ndarray
    f: np.ndarray
    J: np.ndarray
    merit_before: float
    merit_after: float
    cons_before: ConstraintEvaluation | None
    cons_after: ConstraintEvaluation | None
    base_scales: np.ndarray
    active_indices: list[int]
    active_names: list[str]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


class DampingIdentifier:
    """Inverse-optimization reverse engineering engine for CODE V trajectories."""

    def __init__(
        self,
        n_rings: int = 3,
        n_arms: int = 6,
        log_lambda_bounds: tuple[float, float] = (-8.0, 6.0),
        step_halving_improvement_margin: float = 0.15,
    ):
        self.n_rings = n_rings
        self.n_arms = n_arms
        self.log_lambda_bounds = log_lambda_bounds
        self.step_halving_improvement_margin = step_halving_improvement_margin

    def _infer_active_indices(
        self,
        cons_before: ConstraintEvaluation | None,
        cons_after: ConstraintEvaluation | None,
        dx_obs: np.ndarray,
    ) -> list[int]:
        """Infer active constraint indices from observed boundary behavior."""
        if cons_before is None or len(cons_before.values) == 0:
            return []

        active: list[int] = []
        for i, (kind, val_b) in enumerate(zip(cons_before.kinds, cons_before.values)):
            if kind == "eq":
                active.append(i)
                continue

            # Inequality constraint c_i <= 0 is inferred active if:
            # 1) Already violated before the step, OR
            # 2) Tight at the boundary after the step while moving onto/along it, OR
            # 3) Linearized prediction lands right on the boundary (within 1e-4).
            val_a = float(cons_after.values[i]) if cons_after is not None else float(val_b)
            lin_a = float(val_b + cons_before.jacobian[i, :] @ dx_obs)
            if (
                val_b > 1e-6
                or (abs(val_a) <= 1e-4 and val_b > -5e-2)
                or (abs(lin_a) <= 1e-4 and val_b > -5e-2)
            ):
                active.append(i)
        return active

    def _precompute_physics(
        self,
        dataset: TrajectoryDataset,
    ) -> tuple[LensSystem, list[_CachedStepPhysics]]:
        """Reconstruct exact float64 Jacobians at every observed trajectory step."""
        base_lens = dataset.reconstruct_initial_lens()
        spec = dataset.reconstruct_constraint_spec()
        n_rings = int(dataset.metadata.get("n_rings", self.n_rings))
        n_arms = int(dataset.metadata.get("n_arms", self.n_arms))

        cached: list[_CachedStepPhysics] = []
        for step in dataset.steps:
            x_t = step.x_array
            dx_obs = step.delta_x_array
            if float(np.linalg.norm(dx_obs)) < 1e-14:
                continue

            lens_before = base_lens.with_variables(x_t)
            m_before = evaluate_merit(lens_before, n_rings=n_rings, n_arms=n_arms, with_grad=True)
            c_before = (
                evaluate_constraints(lens_before, spec, with_grad=True, trace=m_before.trace)
                if spec is not None
                else None
            )

            lens_after = base_lens.with_variables(x_t + dx_obs)
            m_after = evaluate_merit(lens_after, n_rings=n_rings, n_arms=n_arms, with_grad=False)
            c_after = (
                evaluate_constraints(lens_after, spec, with_grad=False, trace=m_after.trace)
                if spec is not None
                else None
            )

            base_scales = _compute_variable_scales(
                lens_before,
                m_before.jacobian,
                c_before.jacobian if c_before is not None else None,
                scale_floor=1e-8,
            )
            act_idx = self._infer_active_indices(c_before, c_after, dx_obs)
            act_names = [c_before.names[i] for i in act_idx] if c_before is not None else []

            cached.append(
                _CachedStepPhysics(
                    cycle=step.cycle,
                    x=x_t,
                    dx_obs=dx_obs,
                    f=m_before.residuals,
                    J=m_before.jacobian,
                    merit_before=m_before.merit,
                    merit_after=m_after.merit,
                    cons_before=c_before,
                    cons_after=c_after,
                    base_scales=base_scales,
                    active_indices=act_idx,
                    active_names=act_names,
                )
            )
        return base_lens, cached

    def _refine_active_sets(self, cached: list[_CachedStepPhysics], w_vec: np.ndarray) -> None:
        """Prune falsely inferred inequalities when dropping them improves KKT step fit."""
        for item in cached:
            if item.cons_before is None or not item.active_indices:
                continue
            eq_set = {i for i, k in enumerate(item.cons_before.kinds) if k == "eq"}
            for _ in range(4):
                ineq_active = [i for i in item.active_indices if i not in eq_set]
                if not ineq_active:
                    break
                cur_out = self._fit_single_step(item, w_vec, allow_alpha_fit=True)
                cur_err = cur_out[4]
                if cur_err < 1e-3:
                    break
                best_drop = None
                best_err = cur_err
                for cand_i in ineq_active:
                    orig_idx = item.active_indices
                    item.active_indices = [idx for idx in orig_idx if idx != cand_i]
                    trial_out = self._fit_single_step(item, w_vec, allow_alpha_fit=True)
                    item.active_indices = orig_idx
                    if trial_out[4] < best_err - 1e-4:
                        best_err = trial_out[4]
                        best_drop = cand_i
                if best_drop is not None:
                    item.active_indices = [idx for idx in item.active_indices if idx != best_drop]
                    item.active_names = [item.cons_before.names[i] for i in item.active_indices]
                else:
                    break

    def _fit_single_step(
        self,
        item: _CachedStepPhysics,
        w_vec: np.ndarray,
        allow_alpha_fit: bool = True,
    ) -> tuple[float, float, np.ndarray, np.ndarray, float, float, float]:
        """Inverse-optimize (lambda_t, alpha_t) for one step under weights `w_vec`.

        Returns:
            (lambda_hat, alpha_hat, dx_pred, mu_hat, rel_err, cos_scaled, cos_raw)
        """
        eff_scales = item.base_scales / np.sqrt(w_vec)
        inv_base = 1.0 / item.base_scales
        dx_obs_s = item.dx_obs * inv_base
        obs_norm_s = max(float(np.linalg.norm(dx_obs_s)), 1e-18)

        if item.active_indices and item.cons_before is not None:
            c_act = item.cons_before.values[item.active_indices]
            C_act = item.cons_before.jacobian[item.active_indices, :]
        else:
            c_act = np.zeros((0,), dtype=np.float64)
            C_act = np.zeros((0, len(item.x)), dtype=np.float64)

        def _predict(log10_lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lam = 10.0 ** float(log10_lam)
            dx_p, mu_p, _ = solve_kkt_dls_step(
                f=item.f,
                J=item.J,
                c_active=c_act,
                C_active=C_act,
                lam=lam,
                col_scales=eff_scales,
                max_scaled_step=None,
            )
            return dx_p, dx_p * inv_base, mu_p

        def _loss_fixed_alpha(log10_lam: float) -> float:
            _, dx_p_s, _ = _predict(log10_lam)
            return float(np.linalg.norm(dx_obs_s - dx_p_s) / obs_norm_s)

        def _loss_free_alpha(log10_lam: float) -> tuple[float, float]:
            _, dx_p_s, _ = _predict(log10_lam)
            denom = float(np.dot(dx_p_s, dx_p_s))
            if denom < 1e-24:
                return 1.0, 1.0
            alpha_opt = float(np.clip(np.dot(dx_p_s, dx_obs_s) / denom, 0.05, 1.05))
            err = float(np.linalg.norm(dx_obs_s - alpha_opt * dx_p_s) / obs_norm_s)
            return err, alpha_opt

        # 1. Coarse log-grid scan for global bracket (avoids local minima)
        lo, hi = self.log_lambda_bounds
        grid = np.linspace(lo, hi, 29)
        grid_errs_full = [_loss_fixed_alpha(lg) for lg in grid]
        best_i = int(np.argmin(grid_errs_full))
        b_lo = grid[max(0, best_i - 1)]
        b_hi = grid[min(len(grid) - 1, best_i + 1)]
        res_full = minimize_scalar(_loss_fixed_alpha, bounds=(b_lo, b_hi), method="bounded")
        lam_full = 10.0 ** float(res_full.x)
        err_full = float(res_full.fun)
        alpha_best = 1.0
        lam_best = lam_full
        err_best = err_full

        # 2. Check if step-halving (alpha < 1.0) explains the step dramatically better
        if allow_alpha_fit and err_full > 1e-3:
            grid_errs_free = [_loss_free_alpha(lg)[0] for lg in grid]
            best_j = int(np.argmin(grid_errs_free))
            f_lo = grid[max(0, best_j - 1)]
            f_hi = grid[min(len(grid) - 1, best_j + 1)]
            res_free = minimize_scalar(
                lambda lg: _loss_free_alpha(lg)[0], bounds=(f_lo, f_hi), method="bounded"
            )
            err_free, alpha_free = _loss_free_alpha(float(res_free.x))
            if err_free < err_full * (1.0 - self.step_halving_improvement_margin) and alpha_free < 0.96:
                lam_best = 10.0 ** float(res_free.x)
                alpha_best = alpha_free
                err_best = err_free

        dx_raw_p, dx_s_p, mu_hat = _predict(np.log10(lam_best))
        dx_pred = alpha_best * dx_raw_p
        dx_pred_s = alpha_best * dx_s_p
        cos_scaled = _cosine(dx_obs_s, dx_pred_s)
        cos_raw = _cosine(item.dx_obs, dx_pred)
        return lam_best, alpha_best, dx_pred, mu_hat, err_best, cos_scaled, cos_raw

    def identify(
        self,
        dataset: TrajectoryDataset,
        identify_group_weights: bool = True,
    ) -> IdentificationReport:
        """Run full black-box System Identification on a `TrajectoryDataset`."""
        base_lens, cached = self._precompute_physics(dataset)
        if not cached:
            raise ValueError("TrajectoryDataset contains no valid non-zero optimization steps.")

        meta = base_lens.variable_metadata()
        var_groups = [variable_group_of(m.kind) for m in meta]
        unique_groups = sorted(set(var_groups))
        ref_group = "curvature" if "curvature" in unique_groups else unique_groups[0]
        free_groups = [g for g in unique_groups if g != ref_group]

        def _weights_from_map(gmap: dict[str, float]) -> np.ndarray:
            return np.asarray([gmap.get(g, 1.0) for g in var_groups], dtype=np.float64)

        def _eval_trajectory_fit(gmap: dict[str, float], allow_alpha: bool = True):
            w_vec = _weights_from_map(gmap)
            errs: list[float] = []
            coss: list[float] = []
            details = []
            for item in cached:
                out = self._fit_single_step(item, w_vec, allow_alpha_fit=allow_alpha)
                errs.append(out[4])
                coss.append(out[5])
                details.append(out)
            return float(np.mean(errs)), float(np.mean(coss)), details

        # 1. Baseline identification with uniform multiplicative damping (all group weights = 1.0)
        uniform_map = {g: 1.0 for g in unique_groups}
        self._refine_active_sets(cached, _weights_from_map(uniform_map))
        err_before, cos_before, details_final = _eval_trajectory_fit(uniform_map, allow_alpha=True)
        best_map = dict(uniform_map)
        err_after, cos_after = err_before, cos_before

        # 2. Global variable-group damping weight identification (if >= 2 distinct groups exist)
        if identify_group_weights and len(free_groups) >= 1 and err_before > 1e-5:
            # Subsample up to 8 evenly spaced cycles during global optimization for speed
            if len(cached) > 8:
                sub_idx = np.linspace(0, len(cached) - 1, 8, dtype=int)
                sub_cached = [cached[int(i)] for i in sub_idx]
            else:
                sub_cached = cached

            def _group_loss(log_w: np.ndarray) -> float:
                clipped = np.clip(log_w, -3.5, 3.5)
                gmap = {ref_group: 1.0}
                for g_name, lw in zip(free_groups, clipped):
                    gmap[g_name] = float(np.exp(lw))
                w_vec = _weights_from_map(gmap)
                total = 0.0
                for item in sub_cached:
                    out = self._fit_single_step(item, w_vec, allow_alpha_fit=True)
                    total += out[4]
                reg = 1e-6 * float(np.dot(clipped, clipped))
                return total / len(sub_cached) + reg

            # Build explicit non-degenerate initial simplex in log-weight space (step = 1.0)
            dim = len(free_groups)
            simplex = np.zeros((dim + 1, dim), dtype=np.float64)
            for k in range(dim):
                simplex[k + 1, k] = 1.0

            res_g = minimize(
                _group_loss,
                x0=np.zeros(dim, dtype=np.float64),
                method="Nelder-Mead",
                options={
                    "initial_simplex": simplex,
                    "maxiter": 120 * dim,
                    "xatol": 1e-2,
                    "fatol": 1e-5,
                },
            )
            cand_map = {ref_group: 1.0}
            for g_name, lw in zip(free_groups, np.clip(res_g.x, -3.5, 3.5)):
                cand_map[g_name] = float(np.exp(lw))

            # Refine inferred active sets under identified weights (drop inactive inequalities
            # whose removal improves step-fit error or that have negative estimated mu)
            w_cand = _weights_from_map(cand_map)
            self._refine_active_sets(cached, w_cand)

            cand_err, cand_cos, cand_details = _eval_trajectory_fit(cand_map, allow_alpha=True)
            if cand_err < err_before:
                best_map = cand_map
                err_after = cand_err
                cos_after = cand_cos
                details_final = cand_details

        # 3. Assemble per-step identification records and fit empirical damping schedule
        step_reports: list[StepIdentification] = []
        accel_ratios: list[float] = []
        brake_ratios: list[float] = []

        for idx, (item, det) in enumerate(zip(cached, details_final)):
            lam_h, alpha_h, dx_pred, mu_h, rel_err, cos_s, cos_r = det

            # Predicted linear merit drop vs. actual merit drop (gain ratio rho_t)
            f_lin = item.f + item.J @ dx_pred
            pred_drop = item.merit_before - 0.5 * float(np.dot(f_lin, f_lin))
            act_drop = item.merit_before - item.merit_after
            gain_ratio = float(act_drop / pred_drop) if abs(pred_drop) > 1e-18 else None

            mu_map = {name: float(val) for name, val in zip(item.active_names, mu_h)}
            step_reports.append(
                StepIdentification(
                    cycle=item.cycle,
                    lambda_hat=float(lam_h),
                    alpha_hat=float(alpha_h),
                    cosine_similarity_scaled=float(cos_s),
                    cosine_similarity_raw=float(cos_r),
                    relative_step_error=float(rel_err),
                    predicted_gain_ratio=gain_ratio,
                    inferred_active_constraints=list(item.active_names),
                    estimated_multipliers=mu_map,
                )
            )

            if idx > 0:
                prev = step_reports[idx - 1]
                ratio = lam_h / max(prev.lambda_hat, 1e-15)
                if prev.alpha_hat >= 0.96 and (prev.predicted_gain_ratio or 0.0) > 0.25:
                    accel_ratios.append(ratio)
                else:
                    brake_ratios.append(ratio)

        cos_s_vals = [s.cosine_similarity_scaled for s in step_reports]
        cos_r_vals = [s.cosine_similarity_raw for s in step_reports]
        rel_errs = [s.relative_step_error for s in step_reports]
        n_halving = sum(1 for s in step_reports if s.alpha_hat < 0.96)

        return IdentificationReport(
            lens_name=dataset.lens_name,
            source=dataset.source,
            n_variables=len(meta),
            n_steps_analyzed=len(step_reports),
            mean_cosine_scaled=float(np.mean(cos_s_vals)),
            median_cosine_scaled=float(np.median(cos_s_vals)),
            min_cosine_scaled=float(np.min(cos_s_vals)),
            mean_cosine_raw=float(np.mean(cos_r_vals)),
            mean_relative_error=float(np.mean(rel_errs)),
            step_halving_cycles=n_halving,
            estimated_accel_lambda_ratio=float(np.median(accel_ratios)) if accel_ratios else None,
            estimated_brake_lambda_ratio=float(np.median(brake_ratios)) if brake_ratios else None,
            group_scaling=GroupScalingResult(
                weights_by_group=best_map,
                before_mean_rel_error=err_before,
                after_mean_rel_error=err_after,
                before_mean_cosine=cos_before,
                after_mean_cosine=cos_after,
            ),
            steps=step_reports,
        )
