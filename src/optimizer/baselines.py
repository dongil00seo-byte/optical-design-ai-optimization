"""Baseline Optimizers (Penalty-Adam & Penalty-L-BFGS-B) for Phase 2 Benchmarking.

Uses the exact same Phase 1 Forward-Mode AD engine (`evaluate_merit` and
`evaluate_constraints`) so comparisons against CODE V-style `CodeVDLSOptimizer`
measure pure algorithmic differences (Exact KKT-DLS vs. 1st-order Adam and
quasi-Newton penalty L-BFGS-B).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import minimize

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    evaluate_constraints,
    evaluate_merit,
)


@dataclass
class BaselineResult:
    """Standardized output for comparing baseline optimizers against KKT-DLS."""

    method: str
    lens: LensSystem
    initial_merit: float
    final_merit: float
    initial_rms_spot_um: float
    final_rms_spot_um: float
    rms_spot_um_by_field: list[float]
    max_eq_violation: float
    max_ineq_violation: float
    iterations: int
    elapsed_sec: float
    merit_history: list[float]


def _penalized_obj_and_grad(
    lens: LensSystem,
    spec: ConstraintSpec | None,
    rho_eq: float,
    rho_ineq: float,
    n_rings: int,
    n_arms: int,
):
    """Evaluate Phi(x) + 0.5*rho_eq*||c_eq||^2 + 0.5*rho_ineq*||max(0, c_ineq)||^2."""
    m = evaluate_merit(lens, n_rings=n_rings, n_arms=n_arms, mode="tra", with_grad=True)
    obj = m.merit
    grad = m.gradient.copy()
    eq_viol = 0.0
    ineq_viol = 0.0

    if spec is not None:
        c = evaluate_constraints(lens, spec, with_grad=True, trace=m.trace)
        eq_viol = c.max_eq_violation
        ineq_viol = c.max_ineq_violation
        for val, kind, c_grad in zip(c.values, c.kinds, c.jacobian):
            if kind == "eq":
                obj += 0.5 * rho_eq * (val * val)
                grad += (rho_eq * val) * c_grad
            elif val > 0.0:
                obj += 0.5 * rho_ineq * (val * val)
                grad += (rho_ineq * val) * c_grad

    return float(obj), grad, m, eq_viol, ineq_viol


def optimize_penalty_adam(
    lens: LensSystem,
    constraint_spec: ConstraintSpec | None = None,
    max_iters: int = 120,
    lr: float = 0.02,
    rho_eq: float = 10.0,
    rho_ineq: float = 10.0,
    n_rings: int = 3,
    n_arms: int = 6,
) -> BaselineResult:
    """Penalty-Adam optimizer operating in scale-normalized lens variables."""
    t0 = time.perf_counter()
    cur_lens = lens.clone()
    x0 = cur_lens.get_variable_vector()
    meta = cur_lens.variable_metadata()
    scales = np.asarray([max(abs(v) * 0.25, m.nominal_scale) for v, m in zip(x0, meta)], dtype=np.float64)

    z = np.zeros_like(x0)  # normalized offset: x = x0 + scales * z
    m_buf = np.zeros_like(x0)
    v_buf = np.zeros_like(x0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    init_obj, _, init_m, init_eq, init_ineq = _penalized_obj_and_grad(
        cur_lens, constraint_spec, rho_eq, rho_ineq, n_rings, n_arms
    )
    best_obj = init_obj
    best_state = (cur_lens.clone(), init_m, init_eq, init_ineq)
    merit_history = [init_m.merit]

    for t in range(1, max_iters + 1):
        obj, grad_x, m_eval, eq_v, ineq_v = _penalized_obj_and_grad(
            cur_lens, constraint_spec, rho_eq, rho_ineq, n_rings, n_arms
        )
        if m_eval.valid_ray_ratio == 1.0 and obj < best_obj:
            best_obj = obj
            best_state = (cur_lens.clone(), m_eval, eq_v, ineq_v)

        grad_z = grad_x * scales
        m_buf = beta1 * m_buf + (1.0 - beta1) * grad_z
        v_buf = beta2 * v_buf + (1.0 - beta2) * (grad_z * grad_z)
        m_hat = m_buf / (1.0 - beta1 ** t)
        v_hat = v_buf / (1.0 - beta2 ** t)

        step_z = -lr * m_hat / (np.sqrt(v_hat) + eps)
        # Guard against TIR jump
        for alpha in (1.0, 0.25, 0.05):
            z_try = z + alpha * step_z
            lens_try = lens.with_variables(x0 + scales * z_try)
            m_chk = evaluate_merit(lens_try, n_rings=n_rings, n_arms=n_arms, with_grad=False)
            if m_chk.valid_ray_ratio == 1.0:
                z = z_try
                cur_lens = lens_try
                merit_history.append(m_chk.merit)
                break

    best_lens, best_m, best_eq, best_ineq = best_state
    return BaselineResult(
        method="Penalty-Adam",
        lens=best_lens,
        initial_merit=init_m.merit,
        final_merit=best_m.merit,
        initial_rms_spot_um=init_m.mean_rms_spot_um,
        final_rms_spot_um=best_m.mean_rms_spot_um,
        rms_spot_um_by_field=list(best_m.rms_spot_um_by_field),
        max_eq_violation=best_eq,
        max_ineq_violation=best_ineq,
        iterations=max_iters,
        elapsed_sec=time.perf_counter() - t0,
        merit_history=merit_history,
    )


def optimize_penalty_lbfgs(
    lens: LensSystem,
    constraint_spec: ConstraintSpec | None = None,
    max_iters: int = 80,
    rho_eq: float = 10.0,
    rho_ineq: float = 10.0,
    n_rings: int = 3,
    n_arms: int = 6,
) -> BaselineResult:
    """Penalty-L-BFGS-B optimizer operating in scale-normalized lens variables."""
    t0 = time.perf_counter()
    x0 = lens.get_variable_vector()
    meta = lens.variable_metadata()
    scales = np.asarray([max(abs(v) * 0.25, m.nominal_scale) for v, m in zip(x0, meta)], dtype=np.float64)

    init_m = evaluate_merit(lens, n_rings=n_rings, n_arms=n_arms, mode="tra", with_grad=False)
    merit_history: list[float] = [init_m.merit]

    def _fun_and_grad(z: np.ndarray):
        lens_cur = lens.with_variables(x0 + scales * z)
        obj, grad_x, m_eval, _, _ = _penalized_obj_and_grad(
            lens_cur, constraint_spec, rho_eq, rho_ineq, n_rings, n_arms
        )
        if m_eval.valid_ray_ratio < 1.0 or not np.isfinite(obj):
            return 1e6, np.zeros_like(z)
        merit_history.append(m_eval.merit)
        return obj, grad_x * scales

    res = minimize(
        _fun_and_grad,
        x0=np.zeros_like(x0),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iters, "ftol": 1e-12, "gtol": 1e-9},
    )

    final_lens = lens.with_variables(x0 + scales * res.x)
    final_m = evaluate_merit(final_lens, n_rings=n_rings, n_arms=n_arms, mode="tra", with_grad=False)
    if constraint_spec is not None:
        final_c = evaluate_constraints(final_lens, constraint_spec, with_grad=False, trace=final_m.trace)
        eq_v, ineq_v = final_c.max_eq_violation, final_c.max_ineq_violation
    else:
        eq_v, ineq_v = 0.0, 0.0

    return BaselineResult(
        method="Penalty-L-BFGS-B",
        lens=final_lens,
        initial_merit=init_m.merit,
        final_merit=final_m.merit,
        initial_rms_spot_um=init_m.mean_rms_spot_um,
        final_rms_spot_um=final_m.mean_rms_spot_um,
        rms_spot_um_by_field=list(final_m.rms_spot_um_by_field),
        max_eq_violation=eq_v,
        max_ineq_violation=ineq_v,
        iterations=int(res.nit),
        elapsed_sec=time.perf_counter() - t0,
        merit_history=merit_history,
    )
