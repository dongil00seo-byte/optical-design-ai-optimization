"""Phase 2 Benchmark Demo: CODE V KKT-DLS vs. Penalty-L-BFGS-B vs. Penalty-Adam.

Compares constrained optical optimization performance on:
1. Perturbed Cooke Triplet 50mm f/4 (N=12 variables, 12 constraints)
2. Mobile 6P 10th-Order Even-Asphere F/2.0 (N=54 variables, 20+ constraints)
3. Global Escape (Isshiki Escape Function) multi-basin search on Cooke Triplet
"""

from __future__ import annotations

import numpy as np

from src.raytracer import (
    ConstraintSpec,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.optimizer import (
    CodeVDLSOptimizer,
    DLSConfig,
    EscapeConfig,
    GlobalEscapeOptimizer,
    optimize_penalty_adam,
    optimize_penalty_lbfgs,
)


def _perturbed_cooke():
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def _print_row(method: str, iters: int, sec: float, merit: float, rms: float, eq_v: float, ineq_v: float):
    print(
        f"  {method:<20s} | {iters:>5d} | {sec:>6.2f}s | {merit:>10.3e} | "
        f"{rms:>8.2f} um | eq={eq_v:>8.2e} | ineq={ineq_v:>8.2e}"
    )


def run_comparison(title: str, lens, spec: ConstraintSpec, dls_cfg: DLSConfig):
    print("=" * 98)
    print(f"Benchmark: {title} (N = {len(lens.variable_metadata())} variables)")
    print("=" * 98)

    dls_res = CodeVDLSOptimizer(dls_cfg).optimize(lens, spec)
    lbfgs_res = optimize_penalty_lbfgs(lens, spec, max_iters=60, rho_eq=50.0, rho_ineq=50.0)
    adam_res = optimize_penalty_adam(lens, spec, max_iters=100, lr=0.02, rho_eq=50.0, rho_ineq=50.0)

    print(f"  Initial Merit = {dls_res.initial_merit:.3e}, Initial Mean RMS Spot = {dls_res.initial_rms_spot_um:.2f} um")
    print("-" * 98)
    print(
        f"  {'Optimizer':<20s} | {'Steps':>5s} | {'Time':>7s} | {'FinalMerit':>10s} | "
        f"{'Mean RMS':>11s} | {'Eq Viol':>11s} | {'Ineq Viol':>13s}"
    )
    print("-" * 98)
    _print_row(
        "CODE V KKT-DLS",
        dls_res.cycles,
        dls_res.elapsed_sec,
        dls_res.final_merit,
        dls_res.final_rms_spot_um,
        dls_res.max_eq_violation,
        dls_res.max_ineq_violation,
    )
    _print_row(
        "Penalty-L-BFGS-B",
        lbfgs_res.iterations,
        lbfgs_res.elapsed_sec,
        lbfgs_res.final_merit,
        lbfgs_res.final_rms_spot_um,
        lbfgs_res.max_eq_violation,
        lbfgs_res.max_ineq_violation,
    )
    _print_row(
        "Penalty-Adam",
        adam_res.iterations,
        adam_res.elapsed_sec,
        adam_res.final_merit,
        adam_res.final_rms_spot_um,
        adam_res.max_eq_violation,
        adam_res.max_ineq_violation,
    )
    print(
        "  KKT-DLS Field RMS   : "
        + ", ".join(f"{f:.1f}deg: {r:.2f} um" for f, r in zip(lens.fields_deg, dls_res.rms_spot_um_by_field))
    )
    print(f"  KKT-DLS Stop Reason : {dls_res.stop_reason} (converged={dls_res.converged})")
    print()


if __name__ == "__main__":
    cooke_spec = ConstraintSpec(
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
    run_comparison(
        "Detuned Cooke Triplet 50mm f/4",
        _perturbed_cooke(),
        cooke_spec,
        DLSConfig(max_cycles=35, lambda_init=1e-2, n_rings=3, n_arms=6),
    )

    mobile_spec = ConstraintSpec(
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
    run_comparison(
        "Mobile 6P 10th-Order Even-Asphere F/2.0",
        make_mobile_6p_asphere(),
        mobile_spec,
        DLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6),
    )

    print("=" * 98)
    print("Global Escape (Isshiki Escape Function + KKT-DLS) Demo on Detuned Cooke Triplet")
    print("=" * 98)
    esc = GlobalEscapeOptimizer(
        EscapeConfig(
            n_escapes=3,
            escape_cycles=6,
            dls_config=DLSConfig(max_cycles=25, n_rings=2, n_arms=4),
        )
    )
    gres = esc.optimize(_perturbed_cooke(), cooke_spec)
    print(f"  Discovered {gres.unique_basins} unique basins out of {gres.all_attempts} runs in {gres.elapsed_sec:.2f}s:")
    for sol in gres.solutions:
        print(
            f"    [{sol.source:<10s}] merit={sol.merit:.3e} | rms={sol.mean_rms_spot_um:6.2f} um | "
            f"eq={sol.max_eq_violation:.2e} | ineq={sol.max_ineq_violation:.2e} | feasible={sol.is_feasible}"
        )
