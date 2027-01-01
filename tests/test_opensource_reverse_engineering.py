"""Phase 3B Verification Suite: Open-Source DLS Reverse Engineering (v1.2.0).

Validates:
1. Optiland 0.7.0 `OptilandLensEvaluator` + `OptilandDLSLogger` white-box
   instrumentation & `TrajectoryDataset` JSON round-trip.
2. Automatic Damping Structure Classification:
   - `additive` (D = I) vs. `multiplicative` (D = diag(||J_j||)) vs.
     `group_multiplicative` (D = diag(sqrt(w_g) ||J_j||)).
3. Inverse Merit Function Weight Recovery (KKT Nullspace-Projected NNLS):
   - Hidden Field Weights (`WTF = 1 : 3 : 6`) recovery
   - Hidden Wavelength Weights (`WTW = 4 : 1 : 1.5`) recovery
4. Optiland Active-Set White-Box vs. Black-Box match rate (>= 85%).
5. SciPy TRF logger & cross-platform fallback (runs even without Optiland).
6. Native Optiland `CookeTriplet` + `minimize(..., method='dls')` check.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.raytracer import (
    ConstraintSpec,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.reverse_engineering import (
    DampingIdentifier,
    OptilandDLSConfig,
    OptilandDLSLogger,
    OracleGroundTruth,
    SciPyTRFConfig,
    SciPyTRFLogger,
    SyntheticCodeVOracle,
    TrajectoryDataset,
    build_residual_group_masks,
    compare_with_whitebox,
    expand_group_weights_to_residuals,
    is_optiland_available,
    run_optiland_native_optic_cooke,
)


def _detuned_cooke():
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def test_damping_type_group_multiplicative_classification():
    """Synthetic group-weighted CODE V oracle must classify as `group_multiplicative`."""
    truth = OracleGroundTruth(
        lambda_init=0.05,
        group_damping_weights={"curvature": 1.0, "thickness": 2.5},
        measurement_noise_rel=1e-5,
        seed=42,
    )
    oracle = SyntheticCodeVOracle(truth, n_rings=2, n_arms=4)
    ds = oracle.record_trajectory(_detuned_cooke(), ConstraintSpec(efl_target=50.0), max_cycles=8)

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(
        ds, identify_group_weights=True, classify_damping_type=True
    )
    assert report.damping_structure is not None
    assert report.damping_structure.detected_type == "group_multiplicative"
    assert report.damping_structure.confidence_margin > 0.5


def test_scipy_trf_logger_and_fingerprinting(tmp_path):
    """SciPy TRF logger must run cross-platform without Optiland and export valid JSON."""
    dlens = _detuned_cooke()
    spec = ConstraintSpec(efl_target=50.0)
    ds, summary = SciPyTRFLogger(
        SciPyTRFConfig(max_nfev=35, x_scale="jac", n_rings=2, n_arms=4)
    ).record_trajectory(dlens, spec)

    assert summary.cycles >= 2
    assert summary.final_rms_spot_um < summary.initial_rms_spot_um
    out = ds.save_json(tmp_path / "scipy_trf.json")
    loaded = TrajectoryDataset.load_json(out)
    assert loaded.source == "scipy_trf_jac"

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(
        loaded, identify_group_weights=False, classify_damping_type=True
    )
    assert report.damping_structure is not None
    assert report.damping_structure.detected_type == "multiplicative"
    # Soft-penalty TRF differs slightly from exact KKT on early EFL-restoration
    # steps, yet clearly aligns with multiplicative scaling (cosine ~ 0.85+).
    assert report.mean_cosine_scaled >= 0.80


@pytest.mark.skipif(not is_optiland_available(), reason="optiland >= 0.7 not installed")
def test_optiland_dls_whitebox_additive_vs_multiplicative_classification():
    """Optiland DLS (x_scale=1.0 vs 'jac') must be distinguished cleanly by DampingIdentifier."""
    dlens = _detuned_cooke()
    eq_spec = ConstraintSpec(efl_target=50.0)
    ident = DampingIdentifier(n_rings=2, n_arms=4)

    # 1) Additive damping (x_scale=1.0)
    ds_add, sum_add = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=10, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(dlens, eq_spec)
    assert sum_add.final_rms_spot_um < sum_add.initial_rms_spot_um
    assert sum_add.max_eq_violation < 1e-4

    rep_add = ident.identify(ds_add, identify_group_weights=True, classify_damping_type=True)
    wb_add = compare_with_whitebox(rep_add, ds_add)
    assert rep_add.damping_structure is not None
    assert rep_add.damping_structure.detected_type == "additive"
    assert wb_add.damping_mode_matched is True
    assert wb_add.active_set_match_rate is not None and wb_add.active_set_match_rate >= 0.90

    # 2) Multiplicative Moré damping (x_scale='jac') on Mobile 6P (ill-conditioned multi-scale)
    mobile = make_mobile_6p_asphere()
    m_spec = ConstraintSpec(efl_target=4.5, ttl_max=6.0, ct_min_glass=0.25, et_min_glass=0.15)
    ds_jac, sum_jac = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=8, x_scale="jac", n_rings=2, n_arms=4)
    ).record_trajectory(mobile, m_spec)
    assert sum_jac.final_rms_spot_um < sum_jac.initial_rms_spot_um
    rep_jac = ident.identify(ds_jac, identify_group_weights=False, classify_damping_type=True)
    wb_jac = compare_with_whitebox(rep_jac, ds_jac)
    assert rep_jac.damping_structure is not None
    assert rep_jac.damping_structure.detected_type == "multiplicative"
    assert wb_jac.damping_mode_matched is True


@pytest.mark.skipif(not is_optiland_available(), reason="optiland >= 0.7 not installed")
def test_optiland_active_set_whitebox_validation():
    """Verify blind Active-Set inference matches Optiland Goldfarb-Idnani KKTController."""
    dlens = _detuned_cooke()
    spec = ConstraintSpec(efl_target=50.0, ttl_max=65.0, ct_min_glass=0.8, et_min_glass=0.4)
    ds, summary = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=10, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(dlens, spec)

    assert summary.max_eq_violation < 1e-6
    assert summary.max_ineq_violation < 1e-5

    report = DampingIdentifier(n_rings=2, n_arms=4).identify(
        ds, identify_group_weights=False, classify_damping_type=True
    )
    wb = compare_with_whitebox(report, ds)
    assert wb.mean_step_cosine >= 0.94
    assert wb.active_set_match_rate is not None and wb.active_set_match_rate >= 0.85


@pytest.mark.skipif(not is_optiland_available(), reason="optiland >= 0.7 not installed")
def test_inverse_merit_weight_recovery_wtf_and_wtw():
    """KKT Nullspace-Projected NNLS must recover hidden field (WTF) & wavelength (WTW) weights."""
    dlens = _detuned_cooke()
    eq_spec = ConstraintSpec(efl_target=50.0)
    ident = DampingIdentifier(n_rings=2, n_arms=4)

    # A) Hidden Field Weights (WTF = 1 : 3 : 6 -> norm 0.3 : 0.9 : 1.8)
    f_names, f_masks = build_residual_group_masks(dlens, n_rings=2, n_arms=4, group_by="field")
    true_wtf = {f_names[0]: 1.0, f_names[1]: 3.0, f_names[2]: 6.0}
    res_w_wtf = expand_group_weights_to_residuals(true_wtf, f_names, f_masks)
    ds_wtf, _ = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=12, x_scale="jac", n_rings=2, n_arms=4)
    ).record_trajectory(dlens, eq_spec, residual_weights=res_w_wtf, true_group_merit_weights=true_wtf)

    rep_wtf = ident.identify(
        ds_wtf, identify_group_weights=False, classify_damping_type=True, recover_merit_weights_by="field"
    )
    mw_f = rep_wtf.merit_weight_recovery
    assert mw_f is not None
    assert mw_f.after_mean_rel_error < mw_f.before_mean_rel_error
    # Recovered ordering must strictly preserve 0deg < 14deg < 20deg
    assert (
        mw_f.weights_by_group[f_names[0]]
        < mw_f.weights_by_group[f_names[1]]
        < mw_f.weights_by_group[f_names[2]]
    )

    # B) Hidden Wavelength Weights (WTW = 4 : 1 : 1.5) under Additive DLS
    w_names, w_masks = build_residual_group_masks(dlens, n_rings=2, n_arms=4, group_by="wavelength")
    true_wtw = {w_names[0]: 4.0, w_names[1]: 1.0, w_names[2]: 1.5}
    res_w_wtw = expand_group_weights_to_residuals(true_wtw, w_names, w_masks)
    ds_wtw, _ = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=12, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(dlens, eq_spec, residual_weights=res_w_wtw, true_group_merit_weights=true_wtw)

    rep_wtw = ident.identify(
        ds_wtw, identify_group_weights=False, classify_damping_type=True, recover_merit_weights_by="wavelength"
    )
    mw_w = rep_wtw.merit_weight_recovery
    wb_w = compare_with_whitebox(rep_wtw, ds_wtw)
    assert mw_w is not None
    assert mw_w.after_mean_rel_error < mw_w.before_mean_rel_error
    assert wb_w.merit_weight_max_rel_error is not None and wb_w.merit_weight_max_rel_error < 0.25


@pytest.mark.skipif(not is_optiland_available(), reason="optiland >= 0.7 not installed")
def test_optiland_native_optic_cooke_interoperability():
    """Verify Optiland's own CookeTriplet + minimize(method='dls') enforces EFL=50mm."""
    res = run_optiland_native_optic_cooke(perturb_scale=1.08, max_nfev=120)
    assert res["final_merit"] < res["initial_merit"]
    assert res["efl_error_mm"] < 1e-2
    assert any("f2" in a for a in res["active_set"])
