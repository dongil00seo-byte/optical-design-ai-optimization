"""Phase 1 Verification & Benchmark Demo (Cooke Triplet + 6P Even-Asphere Lens).

Runs completely offline (Windows PC or Mobile Antigravity Linux Sandbox) with
zero CODE V dependency, printing paraxial specs, polychromatic RMS spot sizes,
AD vs. finite-difference Jacobian verification errors, and timing.
"""

from __future__ import annotations

import time
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    evaluate_constraints,
    evaluate_merit,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)


def central_fd_jacobian(func, x0: np.ndarray, rel_step: float = 1e-5, min_step: float = 1e-8) -> np.ndarray:
    f0 = np.asarray(func(x0), dtype=np.float64)
    J = np.zeros((f0.size, len(x0)), dtype=np.float64)
    for j in range(len(x0)):
        h = max(abs(x0[j]) * rel_step, min_step)
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        J[:, j] = (func(xp) - func(xm)) / (2.0 * h)
    return J


def run_benchmark(name: str, lens, spec: ConstraintSpec) -> None:
    print("=" * 72)
    print(f"Benchmark: {name}  (Variables N = {len(lens.variable_metadata())})")
    print("=" * 72)

    t0 = time.perf_counter()
    merit = evaluate_merit(lens, n_rings=3, n_arms=6, mode="tra", with_grad=True)
    t_ad_ms = (time.perf_counter() - t0) * 1000.0

    p = merit.trace.paraxial
    print(f"  EFL          : {float(p.efl.val):.6f} mm")
    print(f"  BFL          : {float(p.bfl.val):.6f} mm")
    print(f"  EPP          : {float(p.epp.val):.6f} mm")
    print(f"  TTL          : {float(p.ttl.val):.6f} mm")
    print(f"  F/#          : {float(p.f_number.val):.4f}")
    print(f"  Valid Rays   : {merit.valid_ray_ratio * 100:.1f}%")
    print(f"  TRA Merit    : {merit.merit:.6e}  (Residuals M = {len(merit.residuals)})")
    spot_str = ", ".join(f"{f:.1f}deg: {s:.2f} um" for f, s in zip(lens.fields_deg, merit.rms_spot_um_by_field))
    print(f"  RMS Spot     : {spot_str}")
    print(f"  AD Pass Time : {t_ad_ms:.2f} ms  (J shape = {merit.jacobian.shape})")

    # Verify Jacobian against Central Finite Differences
    x0 = lens.get_variable_vector()
    t1 = time.perf_counter()
    J_fd = central_fd_jacobian(
        lambda x: evaluate_merit(lens.with_variables(x), n_rings=3, n_arms=6, mode="tra", with_grad=False).residuals,
        x0,
    )
    t_fd_ms = (time.perf_counter() - t1) * 1000.0
    rel_err = np.linalg.norm(merit.jacobian - J_fd) / max(np.linalg.norm(J_fd), 1e-12)
    print(f"  FD Pass Time : {t_fd_ms:.2f} ms  (AD speedup = {t_fd_ms / max(t_ad_ms, 1e-6):.2f}x)")
    print(f"  AD vs FD Err : {rel_err:.3e}  (PRD Gate < 1.0e-08)")

    # Physical constraints & Jacobian
    cons = evaluate_constraints(lens, spec, with_grad=True, trace=merit.trace)
    print(f"  Constraints  : K = {len(cons.names)}, max_eq_viol = {cons.max_eq_violation:.4e}, max_ineq_viol = {cons.max_ineq_violation:.4e}")
    print()


if __name__ == "__main__":
    run_benchmark(
        "Cooke Triplet 50mm f/4",
        make_cooke_triplet(),
        ConstraintSpec(
            efl_target=50.0,
            ttl_max=65.0,
            ct_min_glass=0.8,
            et_min_glass=0.4,
            max_distortion_pct=2.0,
            max_cra_deg=25.0,
        ),
    )
    run_benchmark(
        "Mobile 6P Even-Asphere F/2.0",
        make_mobile_6p_asphere(),
        ConstraintSpec(
            efl_target=4.5,
            ttl_max=6.0,
            ct_min_glass=0.25,
            et_min_glass=0.15,
            max_distortion_pct=3.0,
            max_cra_deg=35.0,
        ),
    )
