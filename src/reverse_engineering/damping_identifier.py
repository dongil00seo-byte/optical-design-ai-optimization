"""Cross-Platform Inverse Optimization System Identifier (CODE V & Open-Source Reverse Engineering).

Given ONLY observed optimization trajectories `{(x_t, delta_x_t)}` (from real
CODE V COM `AUT; MXC 1; GO` logs, Optiland 0.7+ native KKT-DLS, SciPy TRF,
or synthetic black-box oracles), identifies:
1. **Damping Matrix Structure** (`additive` D = I vs. `multiplicative`
   D = diag(||J_j||) vs. `group_multiplicative` D = diag(sqrt(w_g) ||J_j||))
   via common-metric comparison & BIC/parsimony selection.
2. **Per-cycle effective damping coefficient** `lambda_hat_t` and
   **step-size / step-halving factor** `alpha_hat_t`.
3. **Active inequality constraint working set** `A_hat_t` & Lagrange
   multipliers `mu_hat_t`.
4. **Global variable-group damping weight ratios** `w_group` (curvature vs.
   thickness vs. low-order asphere A4/A6 vs. high-order asphere A8/A10+).
5. **Inverse Merit Function Weight Recovery** (`W_hat`) via KKT
   Nullspace-Projected Non-Negative Least Squares (NNLS), recovering hidden
   field (`WTF`) or wavelength (`WTW`) weights directly from observed steps.
6. **Empirical damping adaptation law** (`lambda_{t+1} / lambda_t` on
   acceleration vs. step-halving cycles) and **White-Box Validation** against
   Optiland / synthetic ground-truth internals.

All operations run in `float64` with zero Windows/COM dependencies, enabling
full reverse engineering analysis on both Windows PC and Mobile Antigravity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import minimize, minimize_scalar, nnls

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
class DampingStructureResult:
    """Automatic classification between Additive, Multiplicative, and Group-Weighted DLS."""

    detected_type: str  # "additive" | "multiplicative" | "group_multiplicative"
    additive_mean_rel_error: float
    additive_mean_cosine: float
    multiplicative_mean_rel_error: float
    multiplicative_mean_cosine: float
    group_multiplicative_mean_rel_error: float
    group_multiplicative_mean_cosine: float
    confidence_margin: float  # Relative error reduction of winner vs runner-up


@dataclass
class MeritWeightRecoveryResult:
    """Recovered hidden Merit Function residual-group weights (e.g., field WTF / wavelength WTW)."""

    group_by: str
    weights_by_group: dict[str, float]  # Normalized so mean weight == 1.0
    before_mean_rel_error: float
    after_mean_rel_error: float
    before_mean_cosine: float
    after_mean_cosine: float
    kkt_residual_norm: float
    n_iterations: int


@dataclass
class WhiteBoxComparisonResult:
    """Quantitative comparison between blind black-box ID and white-box internals."""

    source: str
    true_damping_mode: str | None
    detected_damping_type: str | None
    damping_mode_matched: bool | None
    n_steps_compared: int
    mean_step_cosine: float
    active_set_match_rate: float | None
    lambda_log10_correlation: float | None
    lambda_median_rel_error: float | None
    merit_weight_max_rel_error: float | None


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
    damping_structure: DampingStructureResult | None = None
    merit_weight_recovery: MeritWeightRecoveryResult | None = None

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


def build_residual_group_masks(
    lens: LensSystem,
    n_rings: int = 3,
    n_arms: int = 6,
    group_by: str = "field",
) -> tuple[list[str], list[np.ndarray]]:
    """Build boolean masks partitioning TRA merit residuals into physical groups.

    `evaluate_merit(..., mode='tra')` concatenates `[rx, ry]` where each block
    has shape `(n_fields, n_wl, n_rays)`.

    Args:
        lens: LensSystem defining fields and wavelengths.
        n_rings, n_arms: Pupil grid sampling used during merit evaluation.
        group_by: `"field"` (CODE V `WTF`), `"wavelength"` (`WTW`), or
            `"field_wavelength"`.

    Returns:
        `(group_names, masks)` where each mask is a boolean array of length `M`.
    """
    m_eval = evaluate_merit(lens, n_rings=n_rings, n_arms=n_arms, mode="tra", with_grad=False)
    n_fields = len(lens.fields_deg)
    n_wl = len(lens.wavelengths_nm)
    n_rays = int(m_eval.trace.pupil_xy.shape[0])
    total_m = int(m_eval.residuals.size)
    expected = 2 * n_fields * n_wl * n_rays
    if total_m != expected:
        raise ValueError(f"Residual length mismatch: got {total_m}, expected {expected}.")

    names: list[str] = []
    masks: list[np.ndarray] = []

    if group_by == "field":
        for f_idx, f_deg in enumerate(lens.fields_deg):
            m3 = np.zeros((2, n_fields, n_wl, n_rays), dtype=bool)
            m3[:, f_idx, :, :] = True
            names.append(f"field_{f_idx}_{f_deg:g}deg")
            masks.append(m3.reshape(-1))
    elif group_by == "wavelength":
        for w_idx, wl_nm in enumerate(lens.wavelengths_nm):
            m3 = np.zeros((2, n_fields, n_wl, n_rays), dtype=bool)
            m3[:, :, w_idx, :] = True
            names.append(f"wl_{w_idx}_{wl_nm:.1f}nm")
            masks.append(m3.reshape(-1))
    elif group_by == "field_wavelength":
        for f_idx, f_deg in enumerate(lens.fields_deg):
            for w_idx, wl_nm in enumerate(lens.wavelengths_nm):
                m3 = np.zeros((2, n_fields, n_wl, n_rays), dtype=bool)
                m3[:, f_idx, w_idx, :] = True
                names.append(f"f{f_idx}_{f_deg:g}deg_wl{w_idx}_{wl_nm:.0f}nm")
                masks.append(m3.reshape(-1))
    else:
        raise ValueError(f"Unknown group_by={group_by!r}; expected 'field', 'wavelength', or 'field_wavelength'.")

    return names, masks


def expand_group_weights_to_residuals(
    group_weights: dict[str, float],
    group_names: list[str],
    group_masks: list[np.ndarray],
) -> np.ndarray:
    """Expand a dict of group weights into a per-residual weight vector of shape (M,)."""
    total_m = int(group_masks[0].size)
    w_res = np.ones(total_m, dtype=np.float64)
    for name, mask in zip(group_names, group_masks):
        w_res[mask] = float(group_weights.get(name, 1.0))
    return w_res


def _nullspace_basis(C_act: np.ndarray, n_vars: int, rcond: float = 1e-10) -> np.ndarray:
    """Return an orthonormal basis V2 (N x (N - rank)) for null(C_act)."""
    if C_act.shape[0] == 0:
        return np.eye(n_vars, dtype=np.float64)
    row_norms = np.linalg.norm(C_act, axis=1)
    safe = np.where(row_norms > 1e-14, row_norms, 1.0)
    C_hat = C_act / safe[:, None]
    _, s_vals, Vt = np.linalg.svd(C_hat, full_matrices=True)
    if s_vals.size == 0 or s_vals[0] <= 1e-14:
        return np.eye(n_vars, dtype=np.float64)
    rank = int(np.sum(s_vals > rcond * s_vals[0]))
    return Vt[rank:, :].T


class DampingIdentifier:
    """Inverse-optimization reverse engineering engine for CODE V & open-source DLS trajectories."""

    def __init__(
        self,
        n_rings: int = 3,
        n_arms: int = 6,
        log_lambda_bounds: tuple[float, float] = (-13.0, 6.0),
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

    def _refine_active_sets(
        self,
        cached: list[_CachedStepPhysics],
        w_vec: np.ndarray,
        damping_mode: str = "multiplicative",
        sqrt_res_weights: np.ndarray | None = None,
    ) -> None:
        """Prune falsely inferred inequalities when dropping them improves KKT step fit."""
        for item in cached:
            if item.cons_before is None or not item.active_indices:
                continue
            eq_set = {i for i, k in enumerate(item.cons_before.kinds) if k == "eq"}
            for _ in range(4):
                ineq_active = [i for i in item.active_indices if i not in eq_set]
                if not ineq_active:
                    break
                cur_out = self._fit_single_step(
                    item,
                    w_vec,
                    allow_alpha_fit=True,
                    damping_mode=damping_mode,
                    sqrt_res_weights=sqrt_res_weights,
                )
                cur_err = cur_out[4]
                if cur_err < 1e-3:
                    break
                best_drop = None
                best_err = cur_err
                for cand_i in ineq_active:
                    orig_idx = item.active_indices
                    item.active_indices = [idx for idx in orig_idx if idx != cand_i]
                    trial_out = self._fit_single_step(
                        item,
                        w_vec,
                        allow_alpha_fit=True,
                        damping_mode=damping_mode,
                        sqrt_res_weights=sqrt_res_weights,
                    )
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
        damping_mode: str = "multiplicative",
        sqrt_res_weights: np.ndarray | None = None,
    ) -> tuple[float, float, np.ndarray, np.ndarray, float, float, float]:
        """Inverse-optimize (lambda_t, alpha_t) for one step under weights `w_vec`.

        All candidate damping modes (`additive` vs `multiplicative`) are scored
        in the **exact same** column-normalized metric (`inv_base = 1 / base_scales`)
        so relative step errors are directly comparable across models.

        Returns:
            (lambda_hat, alpha_hat, dx_pred, mu_hat, rel_err, cos_scaled, cos_raw)
        """
        n_vars = len(item.x)
        f_eff = item.f if sqrt_res_weights is None else item.f * sqrt_res_weights
        J_eff = item.J if sqrt_res_weights is None else item.J * sqrt_res_weights[:, None]

        inv_base = 1.0 / item.base_scales
        dx_obs_s = item.dx_obs * inv_base
        obs_norm_s = max(float(np.linalg.norm(dx_obs_s)), 1e-18)

        if damping_mode == "additive":
            # (J^T J + lam * diag(w_vec)) dx = -J^T f  =>  col_scales = 1 / sqrt(w_vec)
            eff_scales = 1.0 / np.sqrt(w_vec)
            col_sq = np.sum(J_eff * J_eff, axis=0)
            pos_sq = col_sq[col_sq > 1e-24]
            center = float(np.log10(np.median(pos_sq))) if pos_sq.size > 0 else 0.0
            lo = min(center - 13.0, -13.0)
            hi = max(center + 7.0, 6.0)
        elif damping_mode == "multiplicative":
            if sqrt_res_weights is None:
                mul_base = item.base_scales
            else:
                col_norms = np.linalg.norm(J_eff, axis=0)
                mul_base = 1.0 / np.maximum(col_norms, 1e-8)
            eff_scales = mul_base / np.sqrt(w_vec)
            lo, hi = self.log_lambda_bounds
        else:
            raise ValueError(f"Unknown damping_mode={damping_mode!r}")

        if item.active_indices and item.cons_before is not None:
            c_act = item.cons_before.values[item.active_indices]
            C_act = item.cons_before.jacobian[item.active_indices, :]
        else:
            c_act = np.zeros((0,), dtype=np.float64)
            C_act = np.zeros((0, n_vars), dtype=np.float64)

        def _predict(log10_lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lam = 10.0 ** float(log10_lam)
            dx_p, mu_p, _ = solve_kkt_dls_step(
                f=f_eff,
                J=J_eff,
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
        grid = np.linspace(lo, hi, 39)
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

    def recover_merit_weights(
        self,
        dataset: TrajectoryDataset,
        group_by: str = "field",
        damping_mode: str = "multiplicative",
        custom_groups: tuple[list[str], list[np.ndarray]] | None = None,
        max_alt_iters: int = 6,
    ) -> MeritWeightRecoveryResult:
        """Recover unknown merit residual-group weights W via KKT-Projected NNLS.

        Uses exact KKT nullspace projection `V2^T C_act^T = 0` to eliminate
        unknown Lagrange multipliers `mu_t`:
            sum_g w_g * V2^T (J_g^T (f_g + J_g dx_t)) + lam_t * V2^T (D_t^2 dx_t) = 0

        - For `damping_mode == "additive"` (`D_t = I`): solves the stacked
          system directly in one exact Non-Negative Least Squares (NNLS) solve.
        - For `damping_mode == "multiplicative"` (`D_t^2 = diag(J_t^T W J_t)`):
          uses alternating exact NNLS + per-step `lambda_t` update, followed by
          optional Nelder-Mead polish on actual KKT-DLS step prediction error.
        """
        base_lens, cached = self._precompute_physics(dataset)
        if not cached:
            raise ValueError("TrajectoryDataset contains no valid non-zero steps.")

        n_rings = int(dataset.metadata.get("n_rings", self.n_rings))
        n_arms = int(dataset.metadata.get("n_arms", self.n_arms))
        if custom_groups is not None:
            group_names, group_masks = custom_groups
        else:
            group_names, group_masks = build_residual_group_masks(
                base_lens, n_rings=n_rings, n_arms=n_arms, group_by=group_by
            )

        n_groups = len(group_names)
        if n_groups < 2:
            raise ValueError(f"Need >= 2 residual groups for merit weight recovery; got {n_groups}.")

        n_vars = len(cached[0].x)
        ones_var = np.ones(n_vars, dtype=np.float64)
        self._refine_active_sets(cached, ones_var, damping_mode=damping_mode)

        # Baseline fit under uniform residual weights (all = 1.0), fixed alpha=1
        # so wrong weights cannot mask directional error via tiny alpha.
        base_errs = []
        base_coss = []
        init_lams = []
        for item in cached:
            out = self._fit_single_step(
                item, ones_var, allow_alpha_fit=False, damping_mode=damping_mode
            )
            init_lams.append(out[0])
            base_errs.append(out[4])
            base_coss.append(out[5])
        err_before = float(np.mean(base_errs))
        cos_before = float(np.mean(base_coss))

        # Precompute per-step nullspace bases & per-group KKT gradient blocks
        # a_{t, g} = V2_t^T (J_{t,g}^T (f_{t,g} + J_{t,g} dx_t))
        # d_{t, g} = V2_t^T (diag(J_{t,g}^T J_{t,g}) * dx_t)  [for multiplicative]
        step_nulls: list[np.ndarray] = []
        step_a: list[np.ndarray] = []       # list of (n_null, n_groups)
        step_d_grp: list[np.ndarray] = []   # list of (n_null, n_groups)
        step_b_add: list[np.ndarray] = []   # list of (n_null,)
        step_row_scales: list[float] = []

        for item in cached:
            if item.active_indices and item.cons_before is not None:
                C_act = item.cons_before.jacobian[item.active_indices, :]
            else:
                C_act = np.zeros((0, n_vars), dtype=np.float64)
            V2 = _nullspace_basis(C_act, n_vars)
            step_nulls.append(V2)
            n_null = V2.shape[1]

            dx_eff = item.dx_obs
            r_lin = item.f + item.J @ dx_eff

            A_t = np.zeros((n_null, n_groups), dtype=np.float64)
            D_t = np.zeros((n_null, n_groups), dtype=np.float64)
            for g_idx, mask in enumerate(group_masks):
                Jg = item.J[mask, :]
                rg = r_lin[mask]
                A_t[:, g_idx] = V2.T @ (Jg.T @ rg)
                col_sq_g = np.sum(Jg * Jg, axis=0)
                D_t[:, g_idx] = V2.T @ (col_sq_g * dx_eff)

            b_add = V2.T @ dx_eff
            row_scale = max(float(np.linalg.norm(A_t)), 1e-18)
            step_a.append(A_t)
            step_d_grp.append(D_t)
            step_b_add.append(b_add)
            step_row_scales.append(row_scale)

        n_steps = len(cached)
        # Solve symmetric KKT-projected NNLS with sum(w) == n_groups constraint
        # (completely invariant to which group has the smallest residual norm,
        # preventing collapse when group 0 is on-axis with tiny spot size).
        anchor_scale = 1.0
        if damping_mode == "additive":
            # Single-shot convex NNLS in [w_0..w_{G-1}, lam_0..lam_{T-1}]:
            #   sum_g w_g * A_t[:, g] + lam_t * b_add_t = 0   for all t
            #   sum_g w_g = n_groups
            total_rows = sum(A.shape[0] for A in step_a)
            n_unknowns = n_groups + n_steps
            M_mat = np.zeros((total_rows + 1, n_unknowns), dtype=np.float64)
            rhs = np.zeros(total_rows + 1, dtype=np.float64)
            row_ptr = 0
            for t in range(n_steps):
                A_t = step_a[t]
                b_t = step_b_add[t]
                s_t = step_row_scales[t]
                nr = A_t.shape[0]
                if nr == 0:
                    continue
                b_norm = max(float(np.linalg.norm(b_t)), 1e-18)
                M_mat[row_ptr : row_ptr + nr, :n_groups] = A_t / s_t
                M_mat[row_ptr : row_ptr + nr, n_groups + t] = b_t / b_norm
                row_ptr += nr
            M_mat[total_rows, :n_groups] = anchor_scale
            rhs[total_rows] = anchor_scale * float(n_groups)
            sol, res_norm = nnls(M_mat, rhs)
            w_raw = np.maximum(sol[:n_groups], 1e-3)
            n_iters_used = 1
        else:
            # Alternating symmetric KKT-projected NNLS for multiplicative damping:
            #   sum_g w_g * (A_t[:, g] + lam_t * D_t[:, g]) = 0,  sum_g w_g = n_groups
            w_raw = np.ones(n_groups, dtype=np.float64)
            lams = list(init_lams)
            res_norm = float("inf")
            n_iters_used = 0
            for it in range(max_alt_iters):
                n_iters_used = it + 1
                rows_list = []
                for t in range(n_steps):
                    if step_a[t].shape[0] == 0:
                        continue
                    C_t = step_a[t] + float(lams[t]) * step_d_grp[t]
                    s_t = max(float(np.linalg.norm(C_t)), 1e-18)
                    rows_list.append(C_t / s_t)
                M_body = np.vstack(rows_list)
                M_mat = np.vstack([M_body, np.full((1, n_groups), anchor_scale, dtype=np.float64)])
                rhs = np.zeros(M_mat.shape[0], dtype=np.float64)
                rhs[-1] = anchor_scale * float(n_groups)
                sol, res_norm = nnls(M_mat, rhs)
                w_new = np.maximum(sol, 1e-3)
                w_new = w_new / float(np.mean(w_new))

                # Re-estimate per-step lambdas under updated weights
                w_map_tmp = {name: float(val) for name, val in zip(group_names, w_new)}
                sqrt_w = np.sqrt(expand_group_weights_to_residuals(w_map_tmp, group_names, group_masks))
                new_lams = []
                for item in cached:
                    out = self._fit_single_step(
                        item,
                        ones_var,
                        allow_alpha_fit=False,
                        damping_mode=damping_mode,
                        sqrt_res_weights=sqrt_w,
                    )
                    new_lams.append(out[0])
                diff = float(np.linalg.norm(w_new - w_raw))
                w_raw = w_new
                lams = new_lams
                if diff < 1e-3:
                    break

        # Normalize recovered weights so mean(w) == 1.0
        w_norm = w_raw / max(float(np.mean(w_raw)), 1e-12)
        w_map = {name: float(val) for name, val in zip(group_names, w_norm)}

        # Polish in log-weight space using actual KKT-DLS step error (handles
        # monotone-Moré scaling & non-zero trust-region offsets cleanly)
        sub_cached = cached[: min(len(cached), 8)]

        def _step_loss_for_merit_w(log_w_free: np.ndarray) -> float:
            clipped = np.clip(log_w_free, -4.0, 4.0)
            w_cand = np.concatenate([[1.0], np.exp(clipped)])
            w_cand = w_cand / float(np.mean(w_cand))
            cmap = {name: float(val) for name, val in zip(group_names, w_cand)}
            sw = np.sqrt(expand_group_weights_to_residuals(cmap, group_names, group_masks))
            tot = 0.0
            for item in sub_cached:
                tot += self._fit_single_step(
                    item,
                    ones_var,
                    allow_alpha_fit=False,
                    damping_mode=damping_mode,
                    sqrt_res_weights=sw,
                )[4]
            return tot / len(sub_cached)

        init_log = np.log(np.maximum(w_norm[1:] / max(w_norm[0], 1e-6), 1e-3))
        nnls_err = _step_loss_for_merit_w(init_log)
        uni_log = np.zeros(n_groups - 1, dtype=np.float64)
        uni_err = _step_loss_for_merit_w(uni_log)
        best_start = init_log if nnls_err <= uni_err else uni_log
        best_start_err = min(nnls_err, uni_err)
        if best_start_err > 1e-4:
            dim = n_groups - 1
            simplex = np.tile(best_start, (dim + 1, 1))
            for k in range(dim):
                simplex[k + 1, k] += 0.8
            res_p = minimize(
                _step_loss_for_merit_w,
                x0=best_start,
                method="Nelder-Mead",
                options={
                    "initial_simplex": simplex,
                    "maxiter": 80 * dim,
                    "xatol": 1e-2,
                    "fatol": 1e-5,
                },
            )
            if float(res_p.fun) < nnls_err:
                w_pol = np.concatenate([[1.0], np.exp(np.clip(res_p.x, -4.0, 4.0))])
                w_norm = w_pol / float(np.mean(w_pol))
                w_map = {name: float(val) for name, val in zip(group_names, w_norm)}

        # Final full-trajectory evaluation under recovered merit weights
        sqrt_w_final = np.sqrt(expand_group_weights_to_residuals(w_map, group_names, group_masks))
        after_errs = []
        after_coss = []
        for item in cached:
            out = self._fit_single_step(
                item,
                ones_var,
                allow_alpha_fit=False,
                damping_mode=damping_mode,
                sqrt_res_weights=sqrt_w_final,
            )
            after_errs.append(out[4])
            after_coss.append(out[5])

        err_after = float(np.mean(after_errs))
        cos_after = float(np.mean(after_coss))
        if err_after > err_before:
            # Guard: never degrade over uniform weights
            w_map = {name: 1.0 for name in group_names}
            err_after = err_before
            cos_after = cos_before

        return MeritWeightRecoveryResult(
            group_by=group_by,
            weights_by_group=w_map,
            before_mean_rel_error=err_before,
            after_mean_rel_error=err_after,
            before_mean_cosine=cos_before,
            after_mean_cosine=cos_after,
            kkt_residual_norm=float(res_norm),
            n_iterations=n_iters_used,
        )

    def identify(
        self,
        dataset: TrajectoryDataset,
        identify_group_weights: bool = True,
        classify_damping_type: bool = True,
        recover_merit_weights_by: str | None = None,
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

        def _eval_trajectory_fit(
            gmap: dict[str, float],
            allow_alpha: bool = True,
            damping_mode: str = "multiplicative",
            sqrt_res_weights: np.ndarray | None = None,
        ):
            w_vec = _weights_from_map(gmap)
            errs: list[float] = []
            coss: list[float] = []
            details = []
            for item in cached:
                out = self._fit_single_step(
                    item,
                    w_vec,
                    allow_alpha_fit=allow_alpha,
                    damping_mode=damping_mode,
                    sqrt_res_weights=sqrt_res_weights,
                )
                errs.append(out[4])
                coss.append(out[5])
                details.append(out)
            return float(np.mean(errs)), float(np.mean(coss)), details

        uniform_map = {g: 1.0 for g in unique_groups}
        ones_w = _weights_from_map(uniform_map)

        # 1. Baseline identification under uniform multiplicative damping
        self._refine_active_sets(cached, ones_w, damping_mode="multiplicative")
        err_mul, cos_mul, details_mul = _eval_trajectory_fit(
            uniform_map, allow_alpha=True, damping_mode="multiplicative"
        )

        # 1b. Compare Additive (D = I) vs. Multiplicative (D = diag(||J_j||))
        err_add = err_mul
        cos_add = cos_mul
        details_add = details_mul
        if classify_damping_type:
            err_add, cos_add, details_add = _eval_trajectory_fit(
                uniform_map, allow_alpha=True, damping_mode="additive"
            )

        best_map = dict(uniform_map)
        err_grp, cos_grp, details_grp = err_mul, cos_mul, details_mul

        # 2. Global variable-group damping weight identification (if >= 2 distinct groups exist)
        # Skip group search only if additive already achieves near-exact fit (< 1e-3)
        should_search_groups = (
            identify_group_weights
            and len(free_groups) >= 1
            and err_mul > 1e-5
            and not (classify_damping_type and err_add < min(1e-3, 0.2 * err_mul))
        )
        if should_search_groups:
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
                    out = self._fit_single_step(
                        item, w_vec, allow_alpha_fit=True, damping_mode="multiplicative"
                    )
                    total += out[4]
                reg = 1e-6 * float(np.dot(clipped, clipped))
                return total / len(sub_cached) + reg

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

            w_cand = _weights_from_map(cand_map)
            self._refine_active_sets(cached, w_cand, damping_mode="multiplicative")

            cand_err, cand_cos, cand_details = _eval_trajectory_fit(
                cand_map, allow_alpha=True, damping_mode="multiplicative"
            )
            if cand_err < err_mul:
                best_map = cand_map
                err_grp = cand_err
                cos_grp = cand_cos
                details_grp = cand_details

        # 2b. Automatic Damping-Type Model Selection (Additive vs Multiplicative vs Group-Multiplicative)
        damping_struct: DampingStructureResult | None = None
        selected_mode = "multiplicative"
        details_final = details_grp if err_grp < err_mul else details_mul
        err_after = min(err_grp, err_mul)
        cos_after = cos_grp if err_grp < err_mul else cos_mul

        if classify_damping_type:
            w_vals = list(best_map.values())
            w_spread = max(w_vals) / max(min(w_vals), 1e-12)
            # Parsimony / BIC rule: promote to group_multiplicative only when
            # non-uniform group weights yield a substantial relative error drop
            # (>= 15%) AND meaningful spread (> 1.15x) over both parameter-free baselines.
            base_best_err = min(err_add, err_mul)
            group_wins = (
                identify_group_weights
                and len(free_groups) >= 1
                and err_grp < base_best_err * 0.85
                and base_best_err > 1e-3
                and w_spread > 1.15
            )

            if group_wins:
                detected_type = "group_multiplicative"
                selected_mode = "multiplicative"
                details_final = details_grp
                err_after = err_grp
                cos_after = cos_grp
                runner_up = base_best_err
                winner_err = err_grp
            elif err_add < err_mul:
                detected_type = "additive"
                selected_mode = "additive"
                self._refine_active_sets(cached, ones_w, damping_mode="additive")
                err_add, cos_add, details_add = _eval_trajectory_fit(
                    uniform_map, allow_alpha=True, damping_mode="additive"
                )
                details_final = details_add
                best_map = dict(uniform_map)
                err_after = err_add
                cos_after = cos_add
                runner_up = min(err_mul, err_grp)
                winner_err = err_add
            else:
                detected_type = "multiplicative"
                selected_mode = "multiplicative"
                details_final = details_mul
                best_map = dict(uniform_map)
                err_after = err_mul
                cos_after = cos_mul
                runner_up = err_add
                winner_err = err_mul

            margin = (runner_up - winner_err) / max(runner_up, 1e-12)
            damping_struct = DampingStructureResult(
                detected_type=detected_type,
                additive_mean_rel_error=float(err_add),
                additive_mean_cosine=float(cos_add),
                multiplicative_mean_rel_error=float(err_mul),
                multiplicative_mean_cosine=float(cos_mul),
                group_multiplicative_mean_rel_error=float(err_grp),
                group_multiplicative_mean_cosine=float(cos_grp),
                confidence_margin=float(max(margin, 0.0)),
            )

        # 2c. Optional Inverse Merit Weight Recovery (WTF / WTW)
        merit_w_result: MeritWeightRecoveryResult | None = None
        if recover_merit_weights_by is not None:
            merit_w_result = self.recover_merit_weights(
                dataset,
                group_by=recover_merit_weights_by,
                damping_mode=selected_mode,
            )
            if merit_w_result.after_mean_rel_error < err_after:
                n_rings = int(dataset.metadata.get("n_rings", self.n_rings))
                n_arms = int(dataset.metadata.get("n_arms", self.n_arms))
                gnames, gmasks = build_residual_group_masks(
                    base_lens, n_rings=n_rings, n_arms=n_arms, group_by=recover_merit_weights_by
                )
                sw = np.sqrt(
                    expand_group_weights_to_residuals(merit_w_result.weights_by_group, gnames, gmasks)
                )
                err_after, cos_after, details_final = _eval_trajectory_fit(
                    best_map,
                    allow_alpha=True,
                    damping_mode=selected_mode,
                    sqrt_res_weights=sw,
                )

        # 3. Assemble per-step identification records and fit empirical damping schedule
        step_reports: list[StepIdentification] = []
        accel_ratios: list[float] = []
        brake_ratios: list[float] = []

        for idx, (item, det) in enumerate(zip(cached, details_final)):
            lam_h, alpha_h, dx_pred, mu_h, rel_err, cos_s, cos_r = det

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
                before_mean_rel_error=err_mul,
                after_mean_rel_error=err_after,
                before_mean_cosine=cos_mul,
                after_mean_cosine=cos_after,
            ),
            steps=step_reports,
            damping_structure=damping_struct,
            merit_weight_recovery=merit_w_result,
        )


def compare_with_whitebox(
    report: IdentificationReport,
    dataset: TrajectoryDataset,
) -> WhiteBoxComparisonResult:
    """Compare blind black-box `IdentificationReport` against Optiland white-box logs."""
    wb = dataset.metadata.get("optiland_whitebox")
    if not wb:
        raise ValueError("TrajectoryDataset has no `optiland_whitebox` metadata to compare against.")

    true_mode = wb.get("damping_mode")
    det_type = report.damping_structure.detected_type if report.damping_structure else None

    mode_match: bool | None = None
    if true_mode is not None and det_type is not None:
        if true_mode == "additive":
            mode_match = det_type == "additive"
        elif true_mode == "multiplicative_more":
            mode_match = det_type in ("multiplicative", "group_multiplicative")

    wb_by_cycle = {int(rec["cycle"]): rec for rec in wb.get("steps", [])}
    active_matches = 0
    active_total = 0
    log_true_lams: list[float] = []
    log_est_lams: list[float] = []
    rel_lam_errs: list[float] = []

    for step_rep in report.steps:
        rec = wb_by_cycle.get(step_rep.cycle)
        if rec is None:
            continue
        active_total += 1
        if set(step_rep.inferred_active_constraints) == set(rec.get("true_active_set", [])):
            active_matches += 1

        t_lam = float(rec.get("true_lambda", 0.0))
        if t_lam > 1e-12:
            e_lam = float(step_rep.lambda_hat)
            log_true_lams.append(float(np.log10(t_lam)))
            log_est_lams.append(float(np.log10(max(e_lam, 1e-15))))
            rel_lam_errs.append(abs(e_lam - t_lam) / t_lam)

    lam_corr: float | None = None
    if len(log_true_lams) >= 2 and float(np.std(log_true_lams)) > 1e-9 and float(np.std(log_est_lams)) > 1e-9:
        lam_corr = float(np.corrcoef(log_true_lams, log_est_lams)[0, 1])

    mw_err: float | None = None
    true_mw = wb.get("true_group_merit_weights")
    if true_mw and report.merit_weight_recovery is not None:
        t_vals = np.array([float(true_mw[k]) for k in true_mw], dtype=np.float64)
        t_norm = {k: float(v / np.mean(t_vals)) for k, v in true_mw.items()}
        est_mw = report.merit_weight_recovery.weights_by_group
        errs = [abs(est_mw[k] - t_norm[k]) / max(t_norm[k], 1e-12) for k in t_norm if k in est_mw]
        if errs:
            mw_err = float(max(errs))

    return WhiteBoxComparisonResult(
        source=dataset.source,
        true_damping_mode=true_mode,
        detected_damping_type=det_type,
        damping_mode_matched=mode_match,
        n_steps_compared=active_total,
        mean_step_cosine=report.mean_cosine_scaled,
        active_set_match_rate=(active_matches / active_total) if active_total > 0 else None,
        lambda_log10_correlation=lam_corr,
        lambda_median_rel_error=float(np.median(rel_lam_errs)) if rel_lam_errs else None,
        merit_weight_max_rel_error=mw_err,
    )
