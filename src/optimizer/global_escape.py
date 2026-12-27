"""CODE V Global Synthesis (`GS`) Reproduction via Isshiki Escape Function.

Implements the physics-based Escape Function global optimization method
(Isshiki, 1998; Forbes & Jones, 1992):
1. Polish the starting lens with `CodeVDLSOptimizer` to find Local Minimum #1.
2. Place a Gaussian repulsion peak (Escape Function) over every discovered
   local minimum in scaled design space and run constrained Escape-KKT-DLS to
   push the system smoothly across the saddle ridge into an adjacent basin
   without violating physical constraints or causing TIR failure.
3. Turn off the Escape Function and polish with clean `CodeVDLSOptimizer` to
   converge into a distinct new local minimum.
4. Deduplicate and rank all discovered lens topologies by feasibility & merit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    evaluate_constraints,
    evaluate_merit,
)
from .codev_dls_repro import (
    CodeVDLSOptimizer,
    DLSConfig,
    OptimizationResult,
    _compute_variable_scales,
    _constraint_l1_violation,
    solve_kkt_dls_step,
)


@dataclass
class EscapeConfig:
    """Configuration for Isshiki Escape Function global search."""

    n_escapes: int = 4
    escape_height_factor: float = 5.0    # H = factor * max(local_merit, 1e-4)
    escape_width: float = 1.5            # W in normalized variable-scale units
    escape_cycles: int = 8               # constrained escape climb iterations
    nudge_scale: float = 0.08            # symmetry-breaking perturbation in scaled units
    dedup_norm_tol: float = 0.15         # normalized distance below which two minima match
    seed: int = 42
    dls_config: DLSConfig = field(default_factory=DLSConfig)
    verbose: bool = False


@dataclass
class GlobalSolution:
    """One discovered local minimum from Global Escape search."""

    solution_id: int
    source: str                          # "initial" or "escape_k"
    lens: LensSystem
    x: np.ndarray
    merit: float
    mean_rms_spot_um: float
    rms_spot_um_by_field: list[float]
    max_eq_violation: float
    max_ineq_violation: float
    is_feasible: bool
    cycles: int


@dataclass
class GlobalEscapeResult:
    """Ranked multi-basin output of Global Escape optimization."""

    best: GlobalSolution
    solutions: list[GlobalSolution]      # unique basins sorted by (feasible, merit)
    all_attempts: int
    unique_basins: int
    elapsed_sec: float


def _base_param_scales(lens: LensSystem, x: np.ndarray) -> np.ndarray:
    meta = lens.variable_metadata()
    return np.asarray(
        [max(abs(val) * 0.25, m.nominal_scale) for val, m in zip(x, meta)],
        dtype=np.float64,
    )


def _escape_residuals_and_jac(
    x: np.ndarray,
    centers: list[np.ndarray],
    heights: list[float],
    width: float,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Isshiki Gaussian Escape residuals and their exact analytical Jacobian.

    Each center x^(j) contributes:
        f_esc,j(x) = sqrt(2 * H_j) * exp(-0.5 * ||S^{-1}(x - x^(j))||^2 / W^2)
    so 0.5 * f_esc,j^2 = H_j * exp(-||S^{-1}(x - x^(j))||^2 / W^2).
    """
    n_vars = len(x)
    n_c = len(centers)
    f_esc = np.zeros(n_c, dtype=np.float64)
    J_esc = np.zeros((n_c, n_vars), dtype=np.float64)
    inv_s2 = 1.0 / (scales * scales)
    inv_w2 = 1.0 / (width * width)

    for j, (xc, h_val) in enumerate(zip(centers, heights)):
        diff = x - xc
        d2 = float(np.sum((diff * diff) * inv_s2))
        val = np.sqrt(2.0 * h_val) * np.exp(-0.5 * d2 * inv_w2)
        f_esc[j] = val
        J_esc[j, :] = -val * (diff * inv_s2 * inv_w2)
    return f_esc, J_esc


class GlobalEscapeOptimizer:
    """Multi-basin global lens optimizer combining Escape Function + KKT-DLS."""

    def __init__(self, config: EscapeConfig | None = None):
        self.config = config or EscapeConfig()

    def _run_escape_push(
        self,
        base_lens: LensSystem,
        x_start: np.ndarray,
        centers: list[np.ndarray],
        heights: list[float],
        scales: np.ndarray,
        constraint_spec: ConstraintSpec | None,
        rng: np.random.Generator,
    ) -> LensSystem:
        """Push lens out of discovered basins along a constrained escape trajectory."""
        cfg = self.config
        dls_cfg = cfg.dls_config

        # Small symmetry-breaking nudge off the hilltop (ensuring valid rays)
        x = x_start.copy()
        for attempt_scale in (cfg.nudge_scale, cfg.nudge_scale * 0.3, cfg.nudge_scale * 0.1):
            direction = rng.normal(size=len(x))
            direction /= max(float(np.linalg.norm(direction)), 1e-12)
            x_nudge = x_start + (attempt_scale * cfg.escape_width) * (direction * scales)
            trial_lens = base_lens.with_variables(x_nudge)
            m_check = evaluate_merit(
                trial_lens,
                n_rings=dls_cfg.n_rings,
                n_arms=dls_cfg.n_arms,
                mode=dls_cfg.merit_mode,
                with_grad=False,
            )
            if m_check.valid_ray_ratio >= dls_cfg.min_valid_ray_ratio:
                x = x_nudge
                break

        cur_lens = base_lens.with_variables(x)
        lam = max(dls_cfg.lambda_init, 1e-1)

        for _ in range(cfg.escape_cycles):
            m_eval = evaluate_merit(
                cur_lens,
                n_rings=dls_cfg.n_rings,
                n_arms=dls_cfg.n_arms,
                mode=dls_cfg.merit_mode,
                reference=dls_cfg.reference,
                opd_weight=dls_cfg.opd_weight,
                with_grad=True,
            )
            if constraint_spec is not None:
                c_eval = evaluate_constraints(
                    cur_lens, constraint_spec, with_grad=True, trace=m_eval.trace
                )
            else:
                c_eval = None

            f_esc, J_esc = _escape_residuals_and_jac(x, centers, heights, cfg.escape_width, scales)
            f_aug = np.concatenate([m_eval.residuals, f_esc])
            J_aug = np.vstack([m_eval.jacobian, J_esc])

            if c_eval is not None and len(c_eval.values) > 0:
                active_idx = [
                    i
                    for i, (k, v) in enumerate(zip(c_eval.kinds, c_eval.values))
                    if k == "eq" or v > 0.0
                ]
                c_act = c_eval.values[active_idx] if active_idx else np.zeros((0,), dtype=np.float64)
                C_act = (
                    c_eval.jacobian[active_idx, :]
                    if active_idx
                    else np.zeros((0, len(x)), dtype=np.float64)
                )
            else:
                c_act = np.zeros((0,), dtype=np.float64)
                C_act = np.zeros((0, len(x)), dtype=np.float64)

            col_scales = _compute_variable_scales(
                cur_lens, J_aug, c_eval.jacobian if c_eval is not None else None, dls_cfg.scale_floor
            )
            dx, _, _ = solve_kkt_dls_step(
                f=f_aug,
                J=J_aug,
                c_active=c_act,
                C_active=C_act,
                lam=lam,
                col_scales=col_scales,
                svd_rcond=dls_cfg.svd_rcond,
                max_scaled_step=dls_cfg.max_scaled_step,
            )

            cur_aug_merit = 0.5 * float(np.dot(f_aug, f_aug))
            cur_viol = _constraint_l1_violation(c_eval) if c_eval is not None else 0.0

            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.1):
                x_try = x + alpha * dx
                lens_try = cur_lens.with_variables(x_try)
                m_try = evaluate_merit(
                    lens_try,
                    n_rings=dls_cfg.n_rings,
                    n_arms=dls_cfg.n_arms,
                    mode=dls_cfg.merit_mode,
                    reference=dls_cfg.reference,
                    opd_weight=dls_cfg.opd_weight,
                    with_grad=False,
                )
                if m_try.valid_ray_ratio < dls_cfg.min_valid_ray_ratio:
                    continue
                f_esc_try, _ = _escape_residuals_and_jac(
                    x_try, centers, heights, cfg.escape_width, scales
                )
                aug_try = m_try.merit + 0.5 * float(np.dot(f_esc_try, f_esc_try))
                c_try = (
                    evaluate_constraints(lens_try, constraint_spec, with_grad=False, trace=m_try.trace)
                    if constraint_spec is not None
                    else None
                )
                viol_try = _constraint_l1_violation(c_try) if c_try is not None else 0.0
                if (aug_try + 10.0 * viol_try) < (cur_aug_merit + 10.0 * cur_viol):
                    x = x_try
                    cur_lens = lens_try
                    accepted = True
                    break
            if not accepted:
                lam = min(lam * 5.0, dls_cfg.lambda_max)

        return cur_lens

    def optimize(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
    ) -> GlobalEscapeResult:
        """Run multi-basin Global Escape + KKT-DLS optimization."""
        t0 = time.perf_counter()
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        dls = CodeVDLSOptimizer(cfg.dls_config)

        # 1. Initial local optimization
        res0 = dls.optimize(lens, constraint_spec)
        scales = _base_param_scales(res0.lens, res0.x_final)

        def _to_solution(sol_id: int, src: str, r: OptimizationResult) -> GlobalSolution:
            feas = (
                r.max_eq_violation <= cfg.dls_config.constraint_tol
                and r.max_ineq_violation <= cfg.dls_config.constraint_tol
            )
            return GlobalSolution(
                solution_id=sol_id,
                source=src,
                lens=r.lens,
                x=r.x_final.copy(),
                merit=r.final_merit,
                mean_rms_spot_um=r.final_rms_spot_um,
                rms_spot_um_by_field=list(r.rms_spot_um_by_field),
                max_eq_violation=r.max_eq_violation,
                max_ineq_violation=r.max_ineq_violation,
                is_feasible=feas,
                cycles=r.cycles,
            )

        unique_sols: list[GlobalSolution] = [_to_solution(0, "initial", res0)]
        centers: list[np.ndarray] = [res0.x_final.copy()]
        heights: list[float] = [cfg.escape_height_factor * max(res0.final_merit, 1e-4)]

        # 2. Iterative Isshiki Escape + Polish rounds
        for k in range(1, cfg.n_escapes + 1):
            # Launch escape from the best discovered solution so far
            ranked_so_far = sorted(unique_sols, key=lambda s: (not s.is_feasible, s.merit))
            anchor = ranked_so_far[0]

            escaped_lens = self._run_escape_push(
                base_lens=anchor.lens,
                x_start=anchor.x,
                centers=centers,
                heights=heights,
                scales=scales,
                constraint_spec=constraint_spec,
                rng=rng,
            )

            # Polish cleanly without escape function
            res_k = dls.optimize(escaped_lens, constraint_spec)
            cand = _to_solution(len(unique_sols), f"escape_{k}", res_k)

            # Deduplicate in normalized design space
            dists = [
                float(np.linalg.norm((cand.x - prev.x) / scales))
                for prev in unique_sols
            ]
            if min(dists) >= cfg.dedup_norm_tol:
                unique_sols.append(cand)
            else:
                # Replace if same basin achieved strictly better merit/feasibility
                nearest = int(np.argmin(dists))
                if (not unique_sols[nearest].is_feasible and cand.is_feasible) or (
                    unique_sols[nearest].is_feasible == cand.is_feasible
                    and cand.merit < unique_sols[nearest].merit
                ):
                    unique_sols[nearest] = cand

            # Always add a repulsion peak at the visited minimum to prevent cycling
            centers.append(res_k.x_final.copy())
            heights.append(cfg.escape_height_factor * max(res_k.final_merit, 1e-4))

            if cfg.verbose:
                print(
                    f"[Escape {k}/{cfg.n_escapes}] merit={cand.merit:.4e} "
                    f"rms={cand.mean_rms_spot_um:.2f}um feas={cand.is_feasible} "
                    f"unique_basins={len(unique_sols)}"
                )

        unique_sols.sort(key=lambda s: (not s.is_feasible, s.merit))
        return GlobalEscapeResult(
            best=unique_sols[0],
            solutions=unique_sols,
            all_attempts=1 + cfg.n_escapes,
            unique_basins=len(unique_sols),
            elapsed_sec=time.perf_counter() - t0,
        )
