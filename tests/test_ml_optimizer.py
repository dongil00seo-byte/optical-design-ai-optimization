"""Phase 4 Verification Suite: L2O Neural Damping, CVAE Proposer, FFT MTF & Multiphysics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    evaluate_merit,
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
    analytical_diffraction_mtf,
    extract_l2o_features,
    generate_synthetic_multiphysics_dataset,
    random_init_and_refine,
)
from src.optimizer.codev_dls_repro import _compute_variable_scales


ROOT = Path(__file__).resolve().parents[1]


def _perturbed_cooke() -> LensSystem:
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def _mobile_6p_spec() -> ConstraintSpec:
    return ConstraintSpec(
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


def test_l2o_feature_extraction_and_serialization(tmp_path: Path):
    lens = make_mobile_6p_asphere()
    m_eval = evaluate_merit(lens, n_rings=2, n_arms=4, with_grad=True)
    col_scales = _compute_variable_scales(lens, m_eval.jacobian, None, 1e-8)

    feat = extract_l2o_features(
        lens=lens,
        f=m_eval.residuals,
        J=m_eval.jacobian,
        col_scales=col_scales,
        prev_lambda=0.1,
        prev_gain_ratio=0.8,
        active_constraint_count=2,
        total_constraint_count=18,
    )
    assert feat.global_feat.shape == (8,)
    assert feat.var_feat.shape == (54, 9)
    assert np.all(np.isfinite(feat.global_feat))
    assert np.all(np.isfinite(feat.var_feat))

    net = L2ODampingNetwork(seed=42)
    pred1 = net.forward(feat, prev_lambda=0.1)
    assert pred1.damping_vec.shape == (54,)
    assert np.all(pred1.damping_vec > 0.0)
    assert 0.0 < pred1.low_rank_gain < 1.0

    # JSON roundtrip exact preservation
    w_path = tmp_path / "l2o_weights.json"
    net.save_json(w_path)
    net_loaded = L2ODampingNetwork.load_json(w_path)
    pred2 = net_loaded.forward(feat, prev_lambda=0.1)
    np.testing.assert_allclose(pred1.damping_vec, pred2.damping_vec, rtol=1e-12, atol=1e-15)
    assert pred1.base_lambda == pytest.approx(pred2.base_lambda, rel=1e-12)


def test_l2o_stage1_imitation_and_mobile_6p_speedup():
    """PRD FR-4.1 Gate: >= 30% cycle reduction vs standard KKT-DLS on Mobile 6P (N=54)."""
    lens = make_mobile_6p_asphere()
    spec = _mobile_6p_spec()

    base = CodeVDLSOptimizer(
        DLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6)
    ).optimize(lens, spec)

    ds_paths = [
        ROOT / "data/trajectories/cooke_triplet_eq_only.json",
        ROOT / "data/trajectories/mobile_6p_asphere_multiscale.json",
    ]
    datasets = [TrajectoryDataset.load_json(p) for p in ds_paths]

    net = L2ODampingNetwork(seed=42)
    hist = net.train_stage1_imitation(datasets, epochs=60, lr=1.5e-2)
    assert hist.final_loss < hist.initial_loss * 0.5

    l2o = L2ODLSOptimizer(
        net,
        L2ODLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6),
    ).optimize(lens, spec)

    # Feasibility and lower final merit
    assert l2o.max_eq_violation < 1e-5
    assert l2o.max_ineq_violation < 1e-5
    assert l2o.final_merit < base.final_merit

    # Cycles to reach baseline's final merit level (7.6e-6) must drop by >= 30%
    target = base.final_merit * 1.02
    base_cyc = next(
        (h.cycle for h in base.history if h.merit <= target and h.max_eq_violation <= 1e-4),
        base.cycles,
    )
    l2o_cyc = next(
        (h.cycle for h in l2o.history if h.merit <= target and h.max_eq_violation <= 1e-4),
        None,
    )
    assert l2o_cyc is not None
    reduction = 1.0 - (l2o_cyc / base_cyc)
    assert reduction >= 0.30, f"Expected >=30% cycle reduction, got {reduction:.1%} ({base_cyc} -> {l2o_cyc})"


def test_l2o_stage2_unrolled_finetuning():
    lens = _perturbed_cooke()
    spec = ConstraintSpec(efl_target=50.0, ttl_max=65.0, bfl_min=35.0, ct_min_glass=0.8, ct_min_air=0.5)

    net = L2ODampingNetwork(seed=7)
    hist = net.train_stage2_unrolled([(lens, spec)], unroll_cycles=6, max_evals=10, n_rings=2, n_arms=4)
    assert len(hist.losses) >= 2
    assert hist.final_loss <= hist.initial_loss + 1e-9

    res = L2ODLSOptimizer(
        net, L2ODLSConfig(max_cycles=20, lambda_init=1e-2, n_rings=2, n_arms=4)
    ).optimize(lens, spec)
    assert res.final_merit < res.initial_merit * 0.05
    assert res.max_eq_violation < 1e-5
    assert res.max_ineq_violation < 1e-5


def test_cvae_starting_point_generator_and_projection():
    cooke = make_cooke_triplet()
    gen = ConditionalLensGenerator(cooke, latent_dim=4, hidden_dim=20, seed=42)
    lib = gen.build_synthetic_design_library(n_samples=20, seed=101)
    assert len(lib) >= 15

    losses = gen.fit(lib, epochs=100, lr=1.5e-2)
    assert losses[-1] < losses[0] * 0.7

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

    gen_res = gen.propose_and_refine(target_spec, n_candidates=6, top_k=2, seed=123)
    rnd_res = random_init_and_refine(cooke, target_spec, n_candidates=6, top_k=2, perturb_scale=0.25, seed=123)

    assert gen_res.valid_candidate_ratio >= 0.80
    assert gen_res.best_result.max_eq_violation < 1e-5
    assert gen_res.best_result.max_ineq_violation < 1e-5
    assert gen_res.best_result.final_merit <= rnd_res.best_result.final_merit * 1.15


def test_differentiable_fft_mtf_physics_and_exact_gradient():
    mtf = DifferentiableFFTMTF(grid_size=24)

    # 1. Exact diffraction limit when OPD == 0
    zero_opd = np.zeros(mtf._n_ap, dtype=np.float64)
    valid_all = np.ones(mtf._n_ap, dtype=bool)
    _, _, _, I_hat, OTF, _ = mtf._single_wavefront_psf_otf(zero_opd, valid_all)
    strehl_ideal = float(np.max(I_hat) / mtf._ideal_psf_peak)
    assert strehl_ideal == pytest.approx(1.0, abs=1e-12)

    mtf_num = np.abs(OTF[: mtf.grid_size, 0])
    mtf_ana = analytical_diffraction_mtf(np.arange(mtf.grid_size), float(mtf.grid_size))
    assert float(np.max(np.abs(mtf_num - mtf_ana))) < 0.015

    # 2. Exact reverse-mode FFT adjoint gradient vs central finite differences
    cooke = make_cooke_triplet()
    ev = mtf.evaluate(cooke, target_freq_lpmm=50.0, with_grad=True)
    assert ev.gradient is not None
    assert 0.0 <= ev.mean_mtf_at_target <= 1.0

    x0 = cooke.get_variable_vector()
    fd_grad = np.zeros_like(x0)
    for j in range(len(x0)):
        h = 1e-6 * max(abs(x0[j]), 1e-3)
        xp = x0.copy()
        xp[j] += h
        xm = x0.copy()
        xm[j] -= h
        lp = mtf.evaluate(cooke.with_variables(xp), target_freq_lpmm=50.0, with_grad=False).mtf_loss
        lm = mtf.evaluate(cooke.with_variables(xm), target_freq_lpmm=50.0, with_grad=False).mtf_loss
        fd_grad[j] = (lp - lm) / (2.0 * h)

    rel_err = float(np.linalg.norm(ev.gradient - fd_grad) / max(np.linalg.norm(fd_grad), 1e-12))
    assert rel_err < 1e-6, f"FFT MTF adjoint gradient relative error too large: {rel_err:.3e}"


def test_multiphysics_surrogate_fit_and_exact_gradient():
    cooke = make_cooke_triplet()
    X, Y = generate_synthetic_multiphysics_dataset(cooke, n_samples=35, seed=77)
    surr = MultiphysicsSurrogate()
    rmses = surr.fit(X, Y)
    assert rmses["ghost_stray_index"] < 1e-3
    assert rmses["rsoft_diff_efficiency"] < 1e-2

    x_test = cooke.get_variable_vector() * 1.015
    pred = surr.predict_with_grad(x_test)
    fd_j = np.zeros_like(pred.jacobian)
    for j in range(len(x_test)):
        h = 1e-6 * max(abs(x_test[j]), 1e-3)
        xp = x_test.copy()
        xp[j] += h
        xm = x_test.copy()
        xm[j] -= h
        fd_j[:, j] = (surr.predict_batch(xp[None, :])[0] - surr.predict_batch(xm[None, :])[0]) / (2.0 * h)

    rel_err = float(np.linalg.norm(pred.jacobian - fd_j) / max(np.linalg.norm(fd_j), 1e-12))
    assert rel_err < 1e-7


def test_hybrid_pipeline_end_to_end():
    cooke = make_cooke_triplet()
    gen = ConditionalLensGenerator(cooke, latent_dim=4, hidden_dim=16, seed=42)
    lib = gen.build_synthetic_design_library(n_samples=16, seed=55)
    gen.fit(lib, epochs=80)

    X_mp, Y_mp = generate_synthetic_multiphysics_dataset(cooke, n_samples=25, seed=77)
    surr = MultiphysicsSurrogate()
    surr.fit(X_mp, Y_mp)

    target_spec = TargetOpticalSpec(
        efl_target=55.0,
        f_number=4.0,
        hfov_deg=18.0,
        ttl_max=72.0,
        bfl_min=36.0,
        constraint_spec=ConstraintSpec(
            efl_target=55.0,
            ttl_max=72.0,
            bfl_min=36.0,
            ct_min_glass=0.8,
            ct_max_glass=8.0,
            ct_min_air=0.5,
            et_min_glass=0.4,
            et_min_air=0.2,
        ),
    )

    pipe = HybridOpticalPipeline(
        generator=gen,
        l2o_network=L2ODampingNetwork(seed=42),
        multiphysics_surrogate=surr,
        config=HybridPipelineConfig(
            n_candidates=5,
            top_k_refine=2,
            mtf_grid_size=20,
            mtf_target_freq_lpmm=50.0,
            mtf_polish_steps=3,
            l2o_config=L2ODLSConfig(max_cycles=15, lambda_init=5e-2, n_rings=2, n_arms=4),
        ),
    )
    report = pipe.run(target_spec)
    assert report.max_eq_violation < 1e-4
    assert report.max_ineq_violation < 1e-4
    assert report.final_rms_spot_um < 50.0
    assert report.mtf_after_polish.mtf_loss <= report.mtf_before_polish.mtf_loss + 1e-4

    # Exported .seq string must parse cleanly back into a LensSystem
    parsed = LensSystem.from_seq_string(report.seq_export)
    assert len(parsed.surfaces) == len(cooke.surfaces)
