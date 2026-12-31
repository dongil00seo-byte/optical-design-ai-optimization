"""Phase 4 ML/DL Optical Optimization Benchmark Demo (Track A + Track B + Track C).

Benchmarks and verifies all Phase 4 PRD v1.1.0 / v1.2.0 targets:
1. Track A (L2O Neural Damping + Low-Rank Preconditioner):
   - Stage 1 imitation warm-start on Phase 3 trajectory datasets
   - Mobile 6P 10th-order even-asphere (N=54) convergence cycle reduction vs
     standard CODE V KKT-DLS (PRD Gate: >= 30% cycle reduction)
2. Track B (Conditional VAE Starting-Point Proposer + Manifold Projection):
   - Unseen specification (EFL=60mm, F/4, HFOV=18deg) vs blind random init
3. Track C (Differentiable FFT PSF/MTF & Multiphysics Surrogate):
   - Exact adjoint gradient verification vs finite differences
   - End-to-End Hybrid Pipeline (Track B -> Track A -> Track C MTF/Ghost polish)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.optimizer import CodeVDLSOptimizer, DLSConfig
from src.reverse_engineering.trajectory_schema import TrajectoryDataset
from src.ml_optimizer import (
    ConditionalLensGenerator,
    DifferentiableFFTMTF,
    HybridOpticalPipeline,
    HybridPipelineConfig,
    L2ODLSConfig,
    L2ODLSOptimizer,
    L2ODampingNetwork,
    MultiphysicsSurrogate,
    TargetOpticalSpec,
    generate_synthetic_multiphysics_dataset,
    random_init_and_refine,
)


ROOT = Path(__file__).resolve().parents[1]


def _cycles_to_merit(res, threshold: float) -> int | None:
    for h in res.history:
        if h.merit <= threshold and h.max_eq_violation <= 1e-4:
            return h.cycle
    return None


def main() -> None:
    print("=" * 98)
    print("Phase 4: AI/ML-Enhanced Optical Optimization Benchmark Suite (Track A + B + C)")
    print("=" * 98)

    # ------------------------------------------------------------------
    # Track A: L2O Neural Damping vs Standard KKT-DLS on Mobile 6P (N=54)
    # ------------------------------------------------------------------
    print("\n[Track A] L2O Neural Damping & Low-Rank Preconditioner on Mobile 6P (N=54)")
    print("-" * 98)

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
    lens_6p = make_mobile_6p_asphere()

    base_res = CodeVDLSOptimizer(
        DLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6)
    ).optimize(lens_6p, mobile_spec)

    datasets = [
        TrajectoryDataset.load_json(ROOT / "data/trajectories/cooke_triplet_eq_only.json"),
        TrajectoryDataset.load_json(ROOT / "data/trajectories/mobile_6p_asphere_multiscale.json"),
    ]
    net = L2ODampingNetwork(seed=42)
    train_s1 = net.train_stage1_imitation(datasets, epochs=60, lr=1.5e-2)

    l2o_opt = L2ODLSOptimizer(
        net,
        L2ODLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6),
    )
    l2o_res = l2o_opt.optimize(lens_6p, mobile_spec)

    print(
        f"  Stage 1 Imitation   : loss {train_s1.initial_loss:.4f} -> {train_s1.final_loss:.4f} "
        f"({train_s1.elapsed_sec:.2f}s)"
    )
    print(
        f"  Standard KKT-DLS    : 35 cyc | merit={base_res.final_merit:.3e} | rms={base_res.final_rms_spot_um:5.2f} um | "
        f"eq={base_res.max_eq_violation:.2e} | time={base_res.elapsed_sec:.2f}s"
    )
    print(
        f"  L2O-DLS (Track A)   : 35 cyc | merit={l2o_res.final_merit:.3e} | rms={l2o_res.final_rms_spot_um:5.2f} um | "
        f"eq={l2o_res.max_eq_violation:.2e} | time={l2o_res.elapsed_sec:.2f}s"
    )

    cycle_metrics = {}
    for target in (5.0e-5, 2.0e-5, 1.0e-5, 7.6e-6):
        bc = _cycles_to_merit(base_res, target)
        lc = _cycles_to_merit(l2o_res, target)
        red = (1.0 - lc / bc) * 100.0 if (bc and lc) else 0.0
        cycle_metrics[f"{target:.1e}"] = {"base_cycles": bc, "l2o_cycles": lc, "reduction_pct": round(red, 2)}
        print(f"  Cycles to Merit <= {target:.1e} : Base={bc:>2} cyc -> L2O={lc:>2} cyc  (Reduction: {red:5.1f}%)")

    # ------------------------------------------------------------------
    # Track B: Conditional VAE Proposer vs Random Init on Unseen Spec
    # ------------------------------------------------------------------
    print("\n[Track B] Conditional VAE Starting-Point Generator vs Random Initialization")
    print("-" * 98)

    cooke = make_cooke_triplet()
    gen = ConditionalLensGenerator(cooke, latent_dim=4, hidden_dim=20, seed=42)
    lib = gen.build_synthetic_design_library(n_samples=24, seed=101)
    elbo_losses = gen.fit(lib, epochs=120, lr=1.5e-2)

    target_spec = TargetOpticalSpec(
        efl_target=60.0,
        f_number=4.0,
        hfov_deg=18.0,
        ttl_max=78.0,
        bfl_min=40.0,
        constraint_spec=ConstraintSpec(
            efl_target=60.0,
            ttl_max=78.0,
            bfl_min=40.0,
            ct_min_glass=0.8,
            ct_max_glass=8.0,
            ct_min_air=0.5,
            et_min_glass=0.4,
            et_min_air=0.2,
        ),
    )
    gen_res = gen.propose_and_refine(target_spec, n_candidates=8, top_k=2, seed=123)
    rnd_res = random_init_and_refine(cooke, target_spec, n_candidates=8, top_k=2, perturb_scale=0.25, seed=123)

    print(f"  CVAE Training       : {len(lib)} designs | ELBO {elbo_losses[0]:.4f} -> {elbo_losses[-1]:.4f}")
    print(
        f"  CVAE + Projection   : valid={gen_res.valid_candidate_ratio:5.0%} | "
        f"merit={gen_res.best_result.final_merit:.3e} | rms={gen_res.best_result.final_rms_spot_um:6.2f} um | "
        f"eq={gen_res.best_result.max_eq_violation:.2e} | time={gen_res.elapsed_sec:.2f}s"
    )
    print(
        f"  Random Init + DLS   : valid={rnd_res.valid_candidate_ratio:5.0%} | "
        f"merit={rnd_res.best_result.final_merit:.3e} | rms={rnd_res.best_result.final_rms_spot_um:6.2f} um | "
        f"eq={rnd_res.best_result.max_eq_violation:.2e} | time={rnd_res.elapsed_sec:.2f}s"
    )

    # ------------------------------------------------------------------
    # Track C & End-to-End Hybrid Pipeline (Track B + A + C)
    # ------------------------------------------------------------------
    print("\n[Track C + Hybrid] Differentiable FFT PSF/MTF, Multiphysics Surrogate & End-to-End Polish")
    print("-" * 98)

    mtf_engine = DifferentiableFFTMTF(grid_size=24)
    ev_mtf = mtf_engine.evaluate(cooke, target_freq_lpmm=50.0, with_grad=True)
    x0 = cooke.get_variable_vector()
    fd_g = np.zeros_like(x0)
    for j in range(len(x0)):
        h = 1e-6 * max(abs(x0[j]), 1e-3)
        xp = x0.copy(); xp[j] += h
        xm = x0.copy(); xm[j] -= h
        fd_g[j] = (
            mtf_engine.evaluate(cooke.with_variables(xp), 50.0, with_grad=False).mtf_loss
            - mtf_engine.evaluate(cooke.with_variables(xm), 50.0, with_grad=False).mtf_loss
        ) / (2.0 * h)
    mtf_grad_err = float(np.linalg.norm(ev_mtf.gradient - fd_g) / max(np.linalg.norm(fd_g), 1e-12))

    X_mp, Y_mp = generate_synthetic_multiphysics_dataset(gen_res.best_result.lens, n_samples=35, seed=77)
    surr = MultiphysicsSurrogate()
    mp_rmse = surr.fit(X_mp, Y_mp)

    pipe = HybridOpticalPipeline(
        generator=gen,
        l2o_network=net,
        multiphysics_surrogate=surr,
        config=HybridPipelineConfig(
            n_candidates=6,
            top_k_refine=2,
            mtf_grid_size=24,
            mtf_target_freq_lpmm=50.0,
            mtf_polish_steps=5,
            l2o_config=L2ODLSConfig(max_cycles=18, lambda_init=5e-2, n_rings=2, n_arms=4),
        ),
    )
    hrep = pipe.run(target_spec)

    print(f"  FFT MTF Adjoint Err : {mtf_grad_err:.3e} (cutoff={ev_mtf.cutoff_freq_lpmm:.1f} lp/mm)")
    print(f"  Surrogate Fit RMSE  : {mp_rmse}")
    print(
        f"  Hybrid Pipeline     : rms={hrep.final_rms_spot_um:.2f} um | eq={hrep.max_eq_violation:.2e} | "
        f"MTF@50: {hrep.mtf_before_polish.mean_mtf_at_target:.4f} -> {hrep.mtf_after_polish.mean_mtf_at_target:.4f} | "
        f"Ghost: {hrep.multiphysics_before.values[0]:.4f} -> {hrep.multiphysics_after.values[0]:.4f} | "
        f"time={hrep.elapsed_sec:.2f}s"
    )

    # Save structured JSON report
    report_path = ROOT / "data/reports/phase4_ml_benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "track_a_mobile_6p": {
            "baseline_final_merit": base_res.final_merit,
            "baseline_final_rms_um": base_res.final_rms_spot_um,
            "l2o_final_merit": l2o_res.final_merit,
            "l2o_final_rms_um": l2o_res.final_rms_spot_um,
            "l2o_max_eq_violation": l2o_res.max_eq_violation,
            "cycle_reductions": cycle_metrics,
        },
        "track_b_cvae_vs_random": {
            "cvae_valid_ratio": gen_res.valid_candidate_ratio,
            "cvae_final_merit": gen_res.best_result.final_merit,
            "cvae_final_rms_um": gen_res.best_result.final_rms_spot_um,
            "random_valid_ratio": rnd_res.valid_candidate_ratio,
            "random_final_merit": rnd_res.best_result.final_merit,
            "random_final_rms_um": rnd_res.best_result.final_rms_spot_um,
        },
        "track_c_and_hybrid": {
            "fft_mtf_grad_rel_err": mtf_grad_err,
            "surrogate_rmse": mp_rmse,
            "hybrid_final_rms_um": hrep.final_rms_spot_um,
            "hybrid_max_eq_violation": hrep.max_eq_violation,
            "mtf50_before_polish": hrep.mtf_before_polish.mean_mtf_at_target,
            "mtf50_after_polish": hrep.mtf_after_polish.mean_mtf_at_target,
            "ghost_before_polish": float(hrep.multiphysics_before.values[0]),
            "ghost_after_polish": float(hrep.multiphysics_after.values[0]),
        },
    }
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Report Saved        : {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
