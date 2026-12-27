"""Phase 3 Verification Suite: CODE V Reverse Engineering & System Identification.

Validates:
1. CODE V `AUT; MXC 1; GO` macro generation & console error-function parser.
2. Self-contained JSON TrajectoryDataset serialization round-trip.
3. Regime A (Cooke Triplet, EFL equality): PRD Gate cosine >= 0.95 & hidden
   group weight / lambda schedule recovery.
4. Regime B (Cooke Triplet, Active-Set inequality collisions): PRD Gate cosine
   >= 0.95 & active constraint inference accuracy.
5. Regime C (Mobile 6P 10th-Order Even-Asphere, N=54): PRD Gate cosine >= 0.95
   & multi-scale group damping hierarchy recovery (A8/A10 > A4/A6 > curvature).
6. Explicit step-halving (alpha = 0.5) detection.
"""

from __future__ import annotations

import numpy as np

from src.raytracer import (
    ConstraintSpec,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.reverse_engineering import (
    CodeVLoggerConfig,
    DampingIdentifier,
    OracleGroundTruth,
    SyntheticCodeVOracle,
    TrajectoryDataset,
    TrajectoryStep,
)
from src.reverse_engineering.codev_trajectory_logger import (
    build_codev_aut_commands,
    parse_codev_merit_from_output,
)


def _detuned_cooke():
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def test_codev_aut_command_generation_and_parser():
    """Verify official CODE V `AUT; MXC 1; GO` generation and output parsing."""
    spec = ConstraintSpec(
        efl_target=50.0,
        ttl_max=65.0,
        ct_min_glass=0.8,
        et_min_glass=0.4,
        max_distortion_pct=2.0,
    )
    cmds = build_codev_aut_commands(spec, CodeVLoggerConfig(step_optimization=True))
    assert cmds[0] == "AUT"
    assert "  MXC 1" in cmds
    assert "  IMP YES" in cmds
    assert "  EFL = 50" in cmds
    assert "  OAL S1..I < 65" in cmds
    assert "  MNT 0.8" in cmds
    assert "  MNE 0.4" in cmds
    assert "  DIS < 2" in cmds
    assert cmds[-1] == "GO"

    sample_out = """
    CYCLE 0   1.42510E+02
    CYCLE 1   3.81245E+01
    FINAL ERROR FUNCTION =  3.81245E+01
    """
    parsed = parse_codev_merit_from_output(sample_out)
    assert parsed is not None and np.isclose(parsed, 38.1245, rtol=1e-6)


def test_trajectory_schema_json_roundtrip(tmp_path):
    """TrajectoryDataset must serialize/deserialize cleanly with exact float64 data."""
    oracle = SyntheticCodeVOracle(OracleGroundTruth(lambda_init=0.05), n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(_detuned_cooke(), ConstraintSpec(efl_target=50.0), max_cycles=4)
    out_file = ds.save_json(tmp_path / "traj.json")
    loaded = TrajectoryDataset.load_json(out_file)

    assert loaded.lens_name == ds.lens_name
    assert len(loaded.steps) == len(ds.steps)
    assert np.allclose(loaded.steps[0].x_array, ds.steps[0].x_array, atol=1e-14)
    assert np.allclose(loaded.steps[0].delta_x_array, ds.steps[0].delta_x_array, atol=1e-14)


def test_regime_a_cooke_eq_only_recovery():
    """PRD Gate: Regime A equality-constrained recovery (cosine >= 0.99, w_t ~ 2.0)."""
    truth = OracleGroundTruth(
        lambda_init=0.04,
        group_damping_weights={"curvature": 1.0, "thickness": 2.0},
        measurement_noise_rel=1e-5,
        seed=11,
    )
    oracle = SyntheticCodeVOracle(truth, n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(_detuned_cooke(), ConstraintSpec(efl_target=50.0), max_cycles=10)

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(ds, identify_group_weights=True)

    assert report.mean_cosine_scaled >= 0.99, f"cosine={report.mean_cosine_scaled:.4f}"
    assert report.mean_relative_error < 0.05
    w_t = report.group_scaling.weights_by_group["thickness"]
    assert 1.65 <= w_t <= 2.35, f"Recovered thickness weight={w_t:.3f}, expected ~2.0"

    # Compare identified lambdas against hidden ground-truth lambdas
    gt_lams = ds.metadata["oracle_ground_truth"]["true_lambdas"]
    est_lams = [s.lambda_hat for s in report.steps]
    rel_lam_errs = [abs(e - t) / t for e, t in zip(est_lams, gt_lams)]
    assert float(np.median(rel_lam_errs)) < 0.15, f"Median lambda rel err={np.median(rel_lam_errs):.3f}"


def test_regime_b_cooke_active_set_collision_recovery():
    """PRD Gate: Regime B inequality boundary collision recovery (cosine >= 0.95)."""
    truth = OracleGroundTruth(
        lambda_init=0.05,
        group_damping_weights={"curvature": 1.0, "thickness": 2.5},
        measurement_noise_rel=1e-5,
        seed=22,
    )
    spec = ConstraintSpec(
        efl_target=50.0,
        ttl_max=65.0,
        bfl_min=35.0,
        ct_min_glass=0.8,
        ct_max_glass=6.0,
        ct_min_air=0.5,
        et_min_glass=0.4,
        et_min_air=0.2,
    )
    oracle = SyntheticCodeVOracle(truth, n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(_detuned_cooke(), spec, max_cycles=12)

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(ds, identify_group_weights=True)
    assert report.mean_cosine_scaled >= 0.95, f"cosine={report.mean_cosine_scaled:.4f}"

    # Verify active-set inference matches hidden ground truth
    gt_active = ds.metadata["oracle_ground_truth"]["true_active_sets"]
    matches = sum(
        1 for s, gt in zip(report.steps, gt_active) if set(s.inferred_active_constraints) == set(gt)
    )
    match_rate = matches / len(report.steps)
    assert match_rate >= 0.80, f"Active-set match rate={match_rate:.2f}"


def test_regime_c_mobile_6p_multiscale_asphere_recovery():
    """PRD Gate: Regime C 54-var 6P even-asphere recovery (cosine >= 0.95 & weight order)."""
    truth = OracleGroundTruth(
        lambda_init=0.15,
        group_damping_weights={
            "curvature": 1.0,
            "thickness": 2.5,
            "conic": 2.0,
            "asphere_low": 4.0,
            "asphere_high": 9.0,
        },
        max_scaled_step=2.0,
        measurement_noise_rel=1e-5,
        seed=33,
    )
    spec = ConstraintSpec(
        efl_target=4.5,
        ttl_max=6.0,
        ct_min_glass=0.25,
        et_min_glass=0.15,
    )
    oracle = SyntheticCodeVOracle(truth, n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(make_mobile_6p_asphere(), spec, max_cycles=10)

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(ds, identify_group_weights=True)
    assert report.mean_cosine_scaled >= 0.95, f"6P cosine={report.mean_cosine_scaled:.4f}"
    assert report.group_scaling.after_mean_rel_error < report.group_scaling.before_mean_rel_error

    w = report.group_scaling.weights_by_group
    assert w["asphere_high"] > w["asphere_low"] > w["curvature"], f"Recovered weights={w}"


def test_step_halving_detection():
    """Verify DampingIdentifier detects explicit step-halving (alpha = 0.5)."""
    truth = OracleGroundTruth(
        lambda_init=0.02,
        group_damping_weights={"curvature": 1.0, "thickness": 1.0},
        measurement_noise_rel=0.0,
    )
    oracle = SyntheticCodeVOracle(truth, n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(_detuned_cooke(), ConstraintSpec(efl_target=50.0), max_cycles=3)

    # Artificially halve step 0's delta_x to simulate a CODE V step-halving cycle
    s0 = ds.steps[0]
    halved_step = TrajectoryStep(
        cycle=1,
        x=s0.x,
        delta_x=(0.5 * s0.delta_x_array).tolist(),
    )
    ds_half = TrajectoryDataset(
        lens_name=ds.lens_name,
        source="synthetic_step_halving_test",
        initial_seq=ds.initial_seq,
        variable_names=ds.variable_names,
        variable_kinds=ds.variable_kinds,
        constraint_spec=ds.constraint_spec,
        steps=[halved_step],
        metadata={"n_rings": 2, "n_arms": 4},
    )

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(ds_half, identify_group_weights=False)
    assert report.step_halving_cycles == 1
    assert 0.42 <= report.steps[0].alpha_hat <= 0.58, f"alpha_hat={report.steps[0].alpha_hat:.3f}"
    assert report.steps[0].cosine_similarity_scaled >= 0.999
