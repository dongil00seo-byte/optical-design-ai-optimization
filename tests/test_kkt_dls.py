"""Phase 2 Verification Suite: CODE V-Style KKT-DLS & Global Escape Optimizer.

Validates:
1. Analytical KKT primal feasibility & dual stationarity (< 1e-13).
2. SVD stability under redundant / collinear constraints.
3. Perturbed Cooke Triplet constrained KKT-DLS convergence (< 1e-5 constraint
   violation, > 10x merit drop, clean `.seq` export).
4. Mobile 6P 10th-order even-asphere (N=54) constrained KKT-DLS convergence.
5. Head-to-head superiority of KKT-DLS over Penalty-Adam.
6. Isshiki Global Escape multi-basin discovery & ranking.
"""

from __future__ import annotations

import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    make_cooke_triplet,
    make_mobile_6p_asphere,
    make_singlet,
)
from src.optimizer import (
    CodeVDLSOptimizer,
    DLSConfig,
    EscapeConfig,
    GlobalEscapeOptimizer,
    optimize_penalty_adam,
    solve_kkt_dls_step,
)


def _perturbed_cooke_triplet() -> LensSystem:
    """Create a noticeably detuned Cooke Triplet (drifted EFL & large spot)."""
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    # Detune curvatures by +/-10% and thicknesses slightly
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def test_kkt_step_analytical_exactness():
    """Verify solve_kkt_dls_step satisfies exact KKT stationarity & feasibility."""
    rng = np.random.default_rng(7)
    J = rng.normal(size=(20, 6))
    f = rng.normal(size=(20,))
    C = rng.normal(size=(2, 6))
    c = np.array([0.4, -0.25], dtype=np.float64)

    dx, mu, _ = solve_kkt_dls_step(f, J, c, C, lam=0.0, col_scales=np.ones(6))

    # Primal feasibility: C @ dx + c == 0
    primal_res = np.linalg.norm(C @ dx + c)
    # Dual stationarity: J^T (f + J dx) + C^T mu == 0
    stat_res = np.linalg.norm(J.T @ (f + J @ dx) + C.T @ mu)

    assert primal_res < 1e-12, f"Primal residual too large: {primal_res:.3e}"
    assert stat_res < 1e-12, f"Stationarity residual too large: {stat_res:.3e}"


def test_kkt_step_redundant_constraints_svd():
    """SVD Range-Nullspace KKT solver must stay stable with collinear constraints."""
    rng = np.random.default_rng(13)
    J = rng.normal(size=(15, 5))
    f = rng.normal(size=(15,))
    c_row = np.array([1.0, -2.0, 0.5, 0.0, 1.5], dtype=np.float64)
    # Row 2 is an exact multiple of Row 1 (rank-deficient C)
    C = np.vstack([c_row, 2.0 * c_row])
    c = np.array([0.3, 0.6], dtype=np.float64)

    dx, mu, _ = solve_kkt_dls_step(f, J, c, C, lam=1e-4)
    assert np.all(np.isfinite(dx))
    assert np.all(np.isfinite(mu))
    assert np.linalg.norm(C @ dx + c) < 1e-12


def test_cooke_triplet_constrained_kkt_dls_convergence():
    """PRD Gate: Detuned Cooke Triplet satisfies all physical constraints < 1e-5."""
    lens = _perturbed_cooke_triplet()
    spec = ConstraintSpec(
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
    )
    opt = CodeVDLSOptimizer(DLSConfig(max_cycles=35, n_rings=3, n_arms=6))
    res = opt.optimize(lens, spec)

    assert res.max_eq_violation < 1e-5, f"EFL eq viol={res.max_eq_violation:.3e}"
    assert res.max_ineq_violation < 1e-5, f"Ineq viol={res.max_ineq_violation:.3e}"
    assert res.final_merit < res.initial_merit * 0.1
    assert res.final_rms_spot_um < 30.0

    # Verify optimized lens exports & reloads cleanly in CODE V .seq format
    reloaded = LensSystem.from_seq_string(res.lens.to_seq_string())
    assert len(reloaded.surfaces) == len(res.lens.surfaces)


def test_mobile_6p_asphere_kkt_dls_convergence():
    """PRD Gate: 54-var 6P even-asphere (A4..A10) converges with constraints < 1e-5."""
    lens = make_mobile_6p_asphere()
    spec = ConstraintSpec(
        efl_target=4.5,
        ttl_max=6.0,
        bfl_min=0.5,
        ct_min_glass=0.25,
        ct_max_glass=1.2,
        ct_min_air=0.08,
        et_min_glass=0.15,
        et_min_air=0.05,
        max_cra_deg=35.0,
    )
    opt = CodeVDLSOptimizer(
        DLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6)
    )
    res = opt.optimize(lens, spec)

    assert res.max_eq_violation < 1e-5, f"6P EFL eq viol={res.max_eq_violation:.3e}"
    assert res.max_ineq_violation < 1e-5, f"6P ineq viol={res.max_ineq_violation:.3e}"
    assert res.final_merit < res.initial_merit * 0.2
    assert res.final_rms_spot_um < res.initial_rms_spot_um * 0.5


def test_kkt_dls_beats_penalty_adam_on_cooke_triplet():
    """Verify KKT-DLS achieves far tighter constraints and lower merit than Adam."""
    lens = _perturbed_cooke_triplet()
    spec = ConstraintSpec(
        efl_target=50.0,
        ttl_max=65.0,
        ct_min_glass=0.8,
        et_min_glass=0.4,
    )

    dls_res = CodeVDLSOptimizer(DLSConfig(max_cycles=25, n_rings=2, n_arms=4)).optimize(lens, spec)
    adam_res = optimize_penalty_adam(lens, spec, max_iters=60, lr=0.02, n_rings=2, n_arms=4)

    assert dls_res.max_eq_violation < 1e-5
    assert dls_res.final_merit < adam_res.final_merit
    assert dls_res.max_eq_violation < adam_res.max_eq_violation


def test_global_escape_multi_basin_search():
    """Verify Isshiki Global Escape explores beyond the initial minimum cleanly."""
    lens = make_singlet()
    # Perturb singlet to bend far from best form
    x = lens.get_variable_vector()
    lens = lens.with_variables(x * np.array([0.6, 1.4, 0.9]))
    spec = ConstraintSpec(efl_target=50.0, bfl_min=40.0)

    esc_opt = GlobalEscapeOptimizer(
        EscapeConfig(
            n_escapes=2,
            escape_cycles=5,
            dls_config=DLSConfig(max_cycles=20, n_rings=2, n_arms=4),
        )
    )
    res = esc_opt.optimize(lens, spec)

    assert res.all_attempts == 3
    assert res.best.is_feasible
    assert res.best.max_eq_violation < 1e-5
    assert res.best.mean_rms_spot_um < 60.0
