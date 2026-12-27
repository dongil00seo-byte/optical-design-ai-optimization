"""CODE V-Style Constrained KKT-DLS Optimizer (float64).

Reproduces the four algorithmic pillars of CODE V `AUT`:
1. Exact Lagrange Multiplier KKT linear system (solved stably via SVD
   Range-Nullspace decomposition — handles ill-conditioned & redundant rows).
2. Active-Set inequality management using exact dual multiplier signs (mu < 0
   drops inactive inequalities; violated inequalities enter the working set).
3. Multiplicative Variable Scaling & Adaptive Damping (balances curvatures,
   thicknesses, conics, and high-order even-asphere coefficients A4..A16).
4. Step Optimization (IMP-like multi-lambda / backtracking search using an
   exact L1 merit filter + TIR valid-ray guard).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from src.raytracer import (
    ConstraintEvaluation,
    ConstraintSpec,
    LensSystem,
    MeritEvaluation,
    evaluate_constraints,
    evaluate_merit,
)


@dataclass
class DLSConfig:
    """Configuration for CODE V-style KKT-DLS optimization."""

    max_cycles: int = 50
    lambda_init: float = 1e-2
    lambda_min: float = 1e-9
    lambda_max: float = 1e8
    step_tol: float = 1e-9
    grad_tol: float = 1e-9
    merit_rel_tol: float = 1e-9
    constraint_tol: float = 1e-6
    min_valid_ray_ratio: float = 1.0
    n_rings: int = 3
    n_arms: int = 6
    merit_mode: str = "tra"
    reference: str = "chief"
    opd_weight: float = 0.01
    # Trust-region cap on normalized variable step ||dx_scaled||_2
    max_scaled_step: float = 5.0
    # Candidate damping multipliers tried during IMP step optimization
    imp_lambda_factors: tuple[float, ...] = (0.25, 1.0, 4.0, 16.0)
    # Line-search backtracking fractions when full step fails acceptance
    backtrack_alphas: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)
    # Active-set inner iterations per cycle to resolve inequality switching
    max_active_set_iters: int = 8
    # Floor for variable column-norm scaling
    scale_floor: float = 1e-8
    # SVD rank tolerance relative to largest singular value of scaled constraints
    svd_rcond: float = 1e-10
    verbose: bool = False


@dataclass
class IterationLog:
    """Per-cycle trajectory record (designed for Phase 3 Reverse Engineering)."""

    cycle: int
    merit: float
    mean_rms_spot_um: float
    rms_spot_um_by_field: list[float]
    max_eq_violation: float
    max_ineq_violation: float
    lambda_used: float
    alpha_used: float
    step_norm: float
    grad_norm: float
    valid_ray_ratio: float
    active_constraints: list[str]
    lagrange_multipliers: dict[str, float]
    x: np.ndarray
    delta_x: np.ndarray


@dataclass
class OptimizationResult:
    """Final output of CODE V-style KKT-DLS optimization."""

    lens: LensSystem
    x_final: np.ndarray
    initial_merit: float
    final_merit: float
    initial_rms_spot_um: float
    final_rms_spot_um: float
    rms_spot_um_by_field: list[float]
    max_eq_violation: float
    max_ineq_violation: float
    converged: bool
    stop_reason: str
    cycles: int
    elapsed_sec: float
    history: list[IterationLog] = field(default_factory=list)


def solve_kkt_dls_step(
    f: np.ndarray,
    J: np.ndarray,
    c_active: np.ndarray,
    C_active: np.ndarray,
    lam: float,
    col_scales: np.ndarray | None = None,
    svd_rcond: float = 1e-10,
    max_scaled_step: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the scaled KKT-DLS subproblem via SVD Range-Nullspace projection.

    Minimizes:
        0.5 * ||f + J * dx||_2^2 + 0.5 * lam * ||S^{-1} dx||_2^2
    subject to:
        C_active * dx + c_active = 0

    where `S = diag(col_scales)` implements CODE V multiplicative variable scaling
    (`s_j = 1 / max(||J[:, j]||_2, floor)` so `S^{-2} = diag(J^T J)`).

    Returns:
        dx: Unscaled parameter step of shape `(N,)`.
        mu: Exact unscaled Lagrange multipliers of shape `(m_active,)`.
        dx_scaled: Normalized parameter step `S^{-1} dx` of shape `(N,)`.
    """
    f = np.asarray(f, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    n_vars = J.shape[1]

    if col_scales is None:
        col_norms = np.linalg.norm(J, axis=0)
        col_scales = 1.0 / np.maximum(col_norms, 1e-8)
    else:
        col_scales = np.asarray(col_scales, dtype=np.float64)

    # Transform to column-normalized coordinates: dx = S * dx_s
    J_s = J * col_scales[None, :]
    H_s = J_s.T @ J_s
    g_s = J_s.T @ f
    H_damped = H_s + (float(lam) * np.eye(n_vars, dtype=np.float64))

    m_act = 0 if c_active is None else len(c_active)
    if m_act == 0:
        dx_s = _solve_spd_safe(H_damped, -g_s)
        if max_scaled_step is not None:
            norm_s = float(np.linalg.norm(dx_s))
            if norm_s > max_scaled_step:
                dx_s = dx_s * (max_scaled_step / norm_s)
        return col_scales * dx_s, np.zeros((0,), dtype=np.float64), dx_s

    c_act = np.asarray(c_active, dtype=np.float64)
    C_s = np.asarray(C_active, dtype=np.float64) * col_scales[None, :]

    # Row-normalize active constraints for numerical balance in SVD
    row_norms = np.linalg.norm(C_s, axis=1)
    row_norms_safe = np.where(row_norms > 1e-14, row_norms, 1.0)
    C_hat = C_s / row_norms_safe[:, None]
    c_hat = c_act / row_norms_safe

    # Full SVD of C_hat (m_act x N)
    U, s_vals, Vt = np.linalg.svd(C_hat, full_matrices=True)
    if s_vals.size == 0 or s_vals[0] <= 1e-14:
        dx_s = _solve_spd_safe(H_damped, -g_s)
        return col_scales * dx_s, np.zeros((m_act,), dtype=np.float64), dx_s

    rank = int(np.sum(s_vals > svd_rcond * s_vals[0]))
    U_r = U[:, :rank]
    s_r = s_vals[:rank]
    V_1 = Vt[:rank, :].T          # (N, rank) range space of C_hat^T
    V_2 = Vt[rank:, :].T          # (N, N - rank) nullspace of C_hat

    # 1. Range-space step: satisfies C_hat * dx_s1 = -c_hat with minimum scaled norm
    # Add tiny Tikhonov damping only if constraint restoration step exceeds trust cap
    dx_s1 = V_1 @ ((U_r.T @ (-c_hat)) / s_r)
    if max_scaled_step is not None:
        norm_1 = float(np.linalg.norm(dx_s1))
        if norm_1 > max_scaled_step:
            dx_s1 = dx_s1 * (max_scaled_step / norm_1)

    # 2. Nullspace step: minimizes damped merit exactly on the constraint manifold
    if V_2.shape[1] > 0:
        H_red = V_2.T @ H_damped @ V_2
        rhs_red = -(V_2.T @ (g_s + H_damped @ dx_s1))
        z = _solve_spd_safe(H_red, rhs_red)
        dx_s2 = V_2 @ z
        if max_scaled_step is not None:
            rem_cap = np.sqrt(max(max_scaled_step ** 2 - float(np.dot(dx_s1, dx_s1)), 0.0))
            norm_2 = float(np.linalg.norm(dx_s2))
            if norm_2 > rem_cap and rem_cap > 0.0:
                dx_s2 = dx_s2 * (rem_cap / norm_2)
        dx_s = dx_s1 + dx_s2
    else:
        dx_s = dx_s1

    # 3. Recover exact Lagrange multipliers from KKT stationarity:
    #    g_s + H_damped @ dx_s + C_hat^T @ mu_hat = 0
    residual_stat = g_s + H_damped @ dx_s
    mu_hat = -(U_r @ ((V_1.T @ residual_stat) / s_r))
    mu = mu_hat / row_norms_safe

    dx = col_scales * dx_s
    return dx, mu, dx_s


def _solve_spd_safe(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-definite system with fallback to ridge/lstsq."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        n = A.shape[0]
        reg = max(float(np.max(np.diag(A))) * 1e-10, 1e-12)
        try:
            return np.linalg.solve(A + reg * np.eye(n, dtype=np.float64), b)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            return sol


def _constraint_l1_violation(cons: ConstraintEvaluation) -> float:
    """Total L1 violation: sum |c_eq| + sum max(0, c_ineq)."""
    if len(cons.values) == 0:
        return 0.0
    total = 0.0
    for val, kind in zip(cons.values, cons.kinds):
        if kind == "eq":
            total += abs(float(val))
        else:
            total += max(0.0, float(val))
    return total


def _compute_variable_scales(
    lens: LensSystem,
    J: np.ndarray,
    C: np.ndarray | None,
    scale_floor: float,
) -> np.ndarray:
    """Compute CODE V multiplicative scaling vector S = diag(s_j).

    Uses residual Jacobian column norms (Meiron multiplicative damping) with a
    fallback to constraint Jacobian norms and nominal physical variable scales
    when a variable has near-zero sensitivity.
    """
    j_norms = np.linalg.norm(J, axis=0)
    if C is not None and C.shape[0] > 0:
        c_norms = np.linalg.norm(C, axis=0)
    else:
        c_norms = np.zeros_like(j_norms)

    meta = lens.variable_metadata()
    nom_inv = np.asarray([1.0 / max(m.nominal_scale, 1e-15) for m in meta], dtype=np.float64)

    # Combined effective sensitivity norm
    eff_norm = np.where(j_norms > scale_floor, j_norms, np.maximum(c_norms, nom_inv * scale_floor))
    eff_norm = np.maximum(eff_norm, scale_floor)
    return 1.0 / eff_norm


class CodeVDLSOptimizer:
    """CODE V `AUT` reproduction: Active-Set KKT-DLS with IMP Step Optimization."""

    def __init__(self, config: DLSConfig | None = None):
        self.config = config or DLSConfig()

    def _eval_state(
        self,
        lens: LensSystem,
        spec: ConstraintSpec | None,
        with_grad: bool,
    ) -> tuple[MeritEvaluation, ConstraintEvaluation]:
        cfg = self.config
        merit_eval = evaluate_merit(
            lens,
            n_rings=cfg.n_rings,
            n_arms=cfg.n_arms,
            mode=cfg.merit_mode,
            reference=cfg.reference,
            opd_weight=cfg.opd_weight,
            with_grad=with_grad,
        )
        if spec is not None:
            cons_eval = evaluate_constraints(
                lens, spec, with_grad=with_grad, trace=merit_eval.trace
            )
        else:
            n_vars = len(lens.variable_metadata())
            cons_eval = ConstraintEvaluation(
                names=[],
                kinds=[],
                values=np.zeros((0,), dtype=np.float64),
                jacobian=np.zeros((0, n_vars), dtype=np.float64) if with_grad else None,
                max_eq_violation=0.0,
                max_ineq_violation=0.0,
            )
        return merit_eval, cons_eval

    def _solve_active_set_step(
        self,
        f: np.ndarray,
        J: np.ndarray,
        cons: ConstraintEvaluation,
        working_ineq: set[int],
        lam: float,
        col_scales: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int], set[int]]:
        """Resolve active inequality set via KKT dual feasibility (mu >= 0)."""
        cfg = self.config
        eq_indices = [i for i, k in enumerate(cons.kinds) if k == "eq"]
        ineq_indices = [i for i, k in enumerate(cons.kinds) if k == "ineq"]

        # Always include currently violated inequalities in the working set
        ws = set(working_ineq)
        for i in ineq_indices:
            if cons.values[i] > cfg.constraint_tol * 0.1:
                ws.add(i)

        dx = np.zeros(J.shape[1], dtype=np.float64)
        mu = np.zeros(0, dtype=np.float64)
        active_idx: list[int] = []

        for _ in range(cfg.max_active_set_iters):
            active_idx = eq_indices + sorted(ws)
            if active_idx:
                c_act = cons.values[active_idx]
                C_act = cons.jacobian[active_idx, :]
            else:
                c_act = np.zeros((0,), dtype=np.float64)
                C_act = np.zeros((0, J.shape[1]), dtype=np.float64)

            dx, mu, _ = solve_kkt_dls_step(
                f=f,
                J=J,
                c_active=c_act,
                C_active=C_act,
                lam=lam,
                col_scales=col_scales,
                svd_rcond=cfg.svd_rcond,
                max_scaled_step=cfg.max_scaled_step,
            )

            # 1. Check if any inactive inequality is predicted to be violated
            worst_add = None
            worst_pred = cfg.constraint_tol * 0.1
            for i in ineq_indices:
                if i in ws:
                    continue
                pred_val = float(cons.values[i] + cons.jacobian[i, :] @ dx)
                if pred_val > worst_pred:
                    worst_pred = pred_val
                    worst_add = i
            if worst_add is not None:
                ws.add(worst_add)
                continue

            # 2. Check dual feasibility of active inequalities: drop most negative mu < 0
            #    (only if currently feasible or nearly feasible)
            n_eq = len(eq_indices)
            worst_drop = None
            worst_mu = -1e-9
            for local_pos, global_i in enumerate(active_idx[n_eq:], start=n_eq):
                if mu[local_pos] < worst_mu and cons.values[global_i] <= cfg.constraint_tol:
                    worst_mu = float(mu[local_pos])
                    worst_drop = global_i

            if worst_drop is not None:
                ws.remove(worst_drop)
                continue

            break

        return dx, mu, active_idx, ws

    def optimize(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
    ) -> OptimizationResult:
        """Run CODE V-style Constrained KKT-DLS optimization."""
        t_start = time.perf_counter()
        cfg = self.config
        cur_lens = lens.clone()
        x = cur_lens.get_variable_vector()

        merit_eval, cons_eval = self._eval_state(cur_lens, constraint_spec, with_grad=True)
        initial_merit = merit_eval.merit
        initial_rms = merit_eval.mean_rms_spot_um

        lam = float(cfg.lambda_init)
        penalty_rho = 0.0
        working_ineq: set[int] = set()
        history: list[IterationLog] = []
        converged = False
        stop_reason = "max_cycles"

        for cycle in range(1, cfg.max_cycles + 1):
            f = merit_eval.residuals
            J = merit_eval.jacobian
            C = cons_eval.jacobian
            col_scales = _compute_variable_scales(cur_lens, J, C, cfg.scale_floor)

            cur_viol = _constraint_l1_violation(cons_eval)
            cur_l1_merit = merit_eval.merit + penalty_rho * cur_viol

            # Check KKT optimality before taking a step
            eq_idx = [i for i, k in enumerate(cons_eval.kinds) if k == "eq"]
            _, mu_probe, active_probe, _ = self._solve_active_set_step(
                f, J, cons_eval, working_ineq, lam=min(lam, 1e-6), col_scales=col_scales
            )
            if len(active_probe) > 0:
                kkt_grad = merit_eval.gradient + C[active_probe, :].T @ mu_probe
            else:
                kkt_grad = merit_eval.gradient
            kkt_grad_norm = float(np.linalg.norm(kkt_grad * col_scales))

            is_feasible = (
                cons_eval.max_eq_violation <= cfg.constraint_tol
                and cons_eval.max_ineq_violation <= cfg.constraint_tol
            )
            if is_feasible and kkt_grad_norm < cfg.grad_tol and cycle > 1:
                converged = True
                stop_reason = "kkt_grad_tol"
                break

            # --- CODE V Step Optimization (IMP): evaluate multiple lambda & alpha candidates ---
            best_cand = None
            best_score = float("inf")

            # Build candidate lambda list centered around current lambda
            cand_lambdas = sorted(
                {
                    float(np.clip(lam * factor, cfg.lambda_min, cfg.lambda_max))
                    for factor in cfg.imp_lambda_factors
                }
            )

            for cand_lam in cand_lambdas:
                dx_c, mu_c, act_idx_c, ws_c = self._solve_active_set_step(
                    f, J, cons_eval, working_ineq, cand_lam, col_scales
                )
                step_norm_c = float(np.linalg.norm(dx_c))
                if not np.all(np.isfinite(dx_c)) or step_norm_c == 0.0:
                    continue

                # Adaptive exact L1 penalty weight (Nocedal-Wright rule, avoiding Maratos effect):
                # Only needs rho > ||mu||_inf; avoid inflating rho 10^4x above |mu| when feasible.
                max_mu = float(np.max(np.abs(mu_c))) if len(mu_c) > 0 else 0.0
                min_rho = 1.0 if cur_viol > 1e-2 else max(1e-3, 0.5 * merit_eval.merit)
                target_rho = max(2.5 * max_mu, min_rho)
                if penalty_rho == 0.0:
                    eff_rho = target_rho
                elif cur_viol <= cfg.constraint_tol * 10.0:
                    # Gently relax inflated rho once near manifold to prevent Maratos stall
                    eff_rho = max(target_rho, 0.5 * penalty_rho)
                else:
                    eff_rho = max(penalty_rho, target_rho)
                base_l1 = merit_eval.merit + eff_rho * cur_viol

                for alpha in cfg.backtrack_alphas:
                    x_try = x + alpha * dx_c
                    lens_try = cur_lens.with_variables(x_try)
                    m_try, c_try = self._eval_state(lens_try, constraint_spec, with_grad=False)
                    if m_try.valid_ray_ratio < cfg.min_valid_ray_ratio:
                        continue
                    if not np.isfinite(m_try.merit):
                        continue

                    viol_try = _constraint_l1_violation(c_try)
                    score_try = m_try.merit + eff_rho * viol_try

                    # Accept if exact L1 merit improves, OR constraint violation drops meaningfully
                    improved = (score_try < base_l1) or (
                        cur_viol > cfg.constraint_tol and viol_try < 0.9 * cur_viol
                    )
                    if improved and score_try < best_score:
                        best_score = score_try
                        best_cand = (
                            x_try,
                            alpha * dx_c,
                            cand_lam,
                            alpha,
                            eff_rho,
                            mu_c,
                            act_idx_c,
                            ws_c,
                        )
                    # If full step alpha=1.0 already improved, no need to backtrack smaller alphas for this lambda
                    if alpha == 1.0 and improved:
                        break

            if best_cand is None:
                # Increase damping aggressively and try recovery on next cycle
                if lam >= cfg.lambda_max * 0.99:
                    converged = is_feasible
                    stop_reason = "damping_saturated"
                    break
                lam = min(lam * 10.0, cfg.lambda_max)
                continue

            (
                x_new,
                dx_used,
                lam_used,
                alpha_used,
                eff_rho,
                mu_used,
                act_idx_used,
                ws_new,
            ) = best_cand

            prev_merit = merit_eval.merit
            prev_viol = cur_viol

            # Commit accepted step and compute fresh Jacobians
            x = x_new
            cur_lens = cur_lens.with_variables(x)
            merit_eval, cons_eval = self._eval_state(cur_lens, constraint_spec, with_grad=True)
            working_ineq = ws_new
            penalty_rho = eff_rho
            lam = float(np.clip(lam_used, cfg.lambda_min, cfg.lambda_max))

            # Adaptive damping adjustment: accelerate toward Gauss-Newton when full step succeeds
            if alpha_used == 1.0 and merit_eval.merit < prev_merit:
                lam = max(lam * 0.5, cfg.lambda_min)
            elif alpha_used < 1.0:
                lam = min(lam * 2.0, cfg.lambda_max)

            act_names = [cons_eval.names[i] for i in act_idx_used]
            mu_map = {cons_eval.names[i]: float(m_val) for i, m_val in zip(act_idx_used, mu_used)}

            step_norm = float(np.linalg.norm(dx_used))
            history.append(
                IterationLog(
                    cycle=cycle,
                    merit=merit_eval.merit,
                    mean_rms_spot_um=merit_eval.mean_rms_spot_um,
                    rms_spot_um_by_field=list(merit_eval.rms_spot_um_by_field),
                    max_eq_violation=cons_eval.max_eq_violation,
                    max_ineq_violation=cons_eval.max_ineq_violation,
                    lambda_used=lam_used,
                    alpha_used=alpha_used,
                    step_norm=step_norm,
                    grad_norm=kkt_grad_norm,
                    valid_ray_ratio=merit_eval.valid_ray_ratio,
                    active_constraints=act_names,
                    lagrange_multipliers=mu_map,
                    x=x.copy(),
                    delta_x=dx_used.copy(),
                )
            )

            if cfg.verbose:
                print(
                    f"[Cycle {cycle:02d}] merit={merit_eval.merit:.4e} "
                    f"rms={merit_eval.mean_rms_spot_um:.2f}um "
                    f"eq={cons_eval.max_eq_violation:.2e} ineq={cons_eval.max_ineq_violation:.2e} "
                    f"lam={lam_used:.2e} alpha={alpha_used:.2f} active={len(act_names)}"
                )

            # Convergence check after update
            now_feasible = (
                cons_eval.max_eq_violation <= cfg.constraint_tol
                and cons_eval.max_ineq_violation <= cfg.constraint_tol
            )
            rel_merit_change = abs(prev_merit - merit_eval.merit) / max(prev_merit, 1e-15)
            viol_change = abs(prev_viol - _constraint_l1_violation(cons_eval))
            if now_feasible and (step_norm < cfg.step_tol or (rel_merit_change < cfg.merit_rel_tol and viol_change < cfg.constraint_tol)):
                converged = True
                stop_reason = "converged"
                break

        # Final exact constraint-manifold projection polish (eliminates O(||dx||^2)
        # nonlinear curvature drift on curved equality/active-inequality manifolds)
        if constraint_spec is not None and (
            cons_eval.max_eq_violation > cfg.constraint_tol
            or cons_eval.max_ineq_violation > cfg.constraint_tol
        ):
            for _ in range(4):
                eq_idx = [i for i, k in enumerate(cons_eval.kinds) if k == "eq"]
                viol_ineq = [
                    i
                    for i, (k, v) in enumerate(zip(cons_eval.kinds, cons_eval.values))
                    if k == "ineq" and v > cfg.constraint_tol * 0.1
                ]
                act_proj = eq_idx + sorted(working_ineq | set(viol_ineq))
                if not act_proj:
                    break
                J_p = merit_eval.jacobian
                C_p = cons_eval.jacobian
                col_scales_p = _compute_variable_scales(cur_lens, J_p, C_p, cfg.scale_floor)
                C_s = C_p[act_proj, :] * col_scales_p[None, :]
                c_a = cons_eval.values[act_proj]
                row_n = np.linalg.norm(C_s, axis=1)
                row_n = np.where(row_n > 1e-14, row_n, 1.0)
                U_p, s_p, Vt_p = np.linalg.svd(C_s / row_n[:, None], full_matrices=False)
                if s_p.size == 0 or s_p[0] <= 1e-14:
                    break
                r_p = int(np.sum(s_p > cfg.svd_rcond * s_p[0]))
                dx_s_proj = Vt_p[:r_p, :].T @ ((U_p[:, :r_p].T @ (-(c_a / row_n))) / s_p[:r_p])
                dx_proj = col_scales_p * dx_s_proj
                lens_p = cur_lens.with_variables(x + dx_proj)
                m_p, c_p = self._eval_state(lens_p, constraint_spec, with_grad=True)
                if m_p.valid_ray_ratio >= cfg.min_valid_ray_ratio and (
                    _constraint_l1_violation(c_p) < _constraint_l1_violation(cons_eval)
                ):
                    x = x + dx_proj
                    cur_lens = lens_p
                    merit_eval, cons_eval = m_p, c_p
                    if (
                        cons_eval.max_eq_violation <= cfg.constraint_tol * 0.1
                        and cons_eval.max_ineq_violation <= cfg.constraint_tol * 0.1
                    ):
                        break
                else:
                    break

        elapsed = time.perf_counter() - t_start
        return OptimizationResult(
            lens=cur_lens,
            x_final=x.copy(),
            initial_merit=initial_merit,
            final_merit=merit_eval.merit,
            initial_rms_spot_um=initial_rms,
            final_rms_spot_um=merit_eval.mean_rms_spot_um,
            rms_spot_um_by_field=list(merit_eval.rms_spot_um_by_field),
            max_eq_violation=cons_eval.max_eq_violation,
            max_ineq_violation=cons_eval.max_ineq_violation,
            converged=converged,
            stop_reason=stop_reason,
            cycles=len(history),
            elapsed_sec=elapsed,
            history=history,
        )
