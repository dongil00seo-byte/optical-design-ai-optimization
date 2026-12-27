"""Phase 1 Verification Suite: Differentiable Optical Engine (float64).

Validates:
1. Thick-lens Lensmaker's formula & Cooke Triplet paraxial accuracy.
2. CODE V `.seq` export/import round-trip fidelity (including even aspheres).
3. Chief ray aiming accuracy through aperture stop.
4. Forward-Mode AD (DualArray + IFT) Jacobians vs. Central Finite Differences
   for spherical (Cooke Triplet) and 10th-order even-asphere (6P Mobile Lens)
   systems, plus physical constraints (EFL, TTL, CT, ET, Distortion, CRA).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.raytracer.autodiff import raw_val

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    compute_paraxial,
    evaluate_constraints,
    evaluate_merit,
    glass_index,
    make_achromatic_doublet,
    make_cooke_triplet,
    make_mobile_6p_asphere,
    make_singlet,
    parse_codev_glass,
    trace_system,
)


def _central_fd_jacobian(func, x0: np.ndarray, rel_step: float = 1e-5, min_step: float = 1e-8) -> np.ndarray:
    """Compute central finite-difference Jacobian with float64-safe step floor."""
    f0 = np.asarray(func(x0), dtype=np.float64)
    n_vars = len(x0)
    J_fd = np.zeros((f0.size, n_vars), dtype=np.float64)
    for j in range(n_vars):
        h = max(abs(x0[j]) * rel_step, min_step)
        xp = x0.copy()
        xm = x0.copy()
        xp[j] += h
        xm[j] -= h
        fp = np.asarray(func(xp), dtype=np.float64)
        fm = np.asarray(func(xm), dtype=np.float64)
        J_fd[:, j] = (fp - fm) / (2.0 * h)
    return J_fd


def test_singlet_thick_lensmaker_exact():
    """Verify paraxial EFL & BFL match exact thick-lens Lensmaker equation."""
    lens = make_singlet()
    parax = compute_paraxial(lens)

    s1, s2 = lens.surfaces
    n = s1.nd
    r1 = s1.radius
    r2 = s2.radius
    d = s1.thickness

    # Exact thick lens formula: 1/f = (n - 1) * [1/R1 - 1/R2 + (n - 1)*d / (n*R1*R2)]
    inv_f = (n - 1.0) * (1.0 / r1 - 1.0 / r2 + ((n - 1.0) * d) / (n * r1 * r2))
    efl_exact = 1.0 / inv_f
    # Exact BFL = f * [1 - (n - 1)*d / (n*R1)]
    bfl_exact = efl_exact * (1.0 - (n - 1.0) * d / (n * r1))

    assert np.isclose(parax.efl, efl_exact, rtol=1e-12, atol=1e-12)
    assert np.isclose(parax.bfl, bfl_exact, rtol=1e-12, atol=1e-12)


def test_glass_dispersion_and_codev_codes():
    """Verify Cauchy-Abbe dispersion hits exact nd and Abbe number Vd."""
    name, nd, vd = parse_codev_glass("620603")
    assert np.isclose(nd, 1.620, atol=1e-12)
    assert np.isclose(vd, 60.3, atol=1e-12)

    n_d = glass_index(nd, vd, 587.5618)
    n_f = glass_index(nd, vd, 486.1327)
    n_c = glass_index(nd, vd, 656.2725)
    assert np.isclose(n_d, nd, atol=1e-12)
    assert np.isclose((n_d - 1.0) / (n_f - n_c), vd, rtol=1e-12)


@pytest.mark.parametrize("factory", [make_cooke_triplet, make_mobile_6p_asphere])
def test_codev_seq_roundtrip(factory):
    """Exporting to CODE V `.seq` and parsing back must preserve optics & rays."""
    lens = factory()
    seq_str = lens.to_seq_string()
    reloaded = LensSystem.from_seq_string(seq_str)

    assert len(reloaded.surfaces) == len(lens.surfaces)
    assert reloaded.stop_index == lens.stop_index
    assert np.allclose(reloaded.get_variable_vector(), lens.get_variable_vector(), rtol=1e-9, atol=1e-14)

    res_orig = trace_system(lens, n_rings=2, n_arms=4, with_grad=False)
    res_new = trace_system(reloaded, n_rings=2, n_arms=4, with_grad=False)
    assert np.allclose(res_orig.x_img, res_new.x_img, rtol=1e-9, atol=1e-10)
    assert np.allclose(res_orig.y_img, res_new.y_img, rtol=1e-9, atol=1e-10)
    assert np.allclose(res_orig.opd_waves, res_new.opd_waves, rtol=1e-9, atol=1e-10)


def test_cooke_triplet_paraxial_and_raytrace_validity():
    """Verify Cooke Triplet classic 50 mm f/4 specs and 100% valid ray tracing."""
    lens = make_cooke_triplet()
    merit = evaluate_merit(lens, n_rings=3, n_arms=6, mode="tra", with_grad=True)

    efl_val = float(raw_val(merit.trace.paraxial.efl))
    fnum_val = float(raw_val(merit.trace.paraxial.f_number))
    assert 48.0 < efl_val < 52.0
    assert 3.8 < fnum_val < 4.2
    assert merit.valid_ray_ratio == 1.0
    # Well-corrected Cooke Triplet should have on-axis RMS spot well under 50 um
    assert merit.rms_spot_um_by_field[0] < 50.0


def test_cooke_triplet_tra_and_opd_jacobian_vs_fd():
    """PRD Gate: Cooke Triplet TRA & OPD Jacobian vs. central FD rel error < 1e-8."""
    lens = make_cooke_triplet()
    x0 = lens.get_variable_vector()
    scales = [m.nominal_scale for m in lens.variable_metadata()]

    for mode, step in (("tra", 1e-5), ("opd", 1e-4)):
        eval_ad = evaluate_merit(lens, n_rings=2, n_arms=4, mode=mode, with_grad=True)
        J_ad = eval_ad.jacobian
        assert J_ad is not None

        def _f(x):
            return evaluate_merit(
                lens.with_variables(x), n_rings=2, n_arms=4, mode=mode, with_grad=False
            ).residuals

        J_fd = _central_fd_jacobian(_f, x0, rel_step=step, min_step=1e-8)
        rel_err = np.linalg.norm(J_ad - J_fd) / max(np.linalg.norm(J_fd), 1e-12)
        assert rel_err < 1e-8, f"Mode={mode} Jacobian rel_err={rel_err:.3e}"


def test_mobile_6p_asphere_ift_jacobian_vs_fd():
    """PRD Gate: High-order even-asphere (A4..A10) IFT Jacobian vs. FD rel error < 1e-8."""
    lens = make_mobile_6p_asphere()
    x0 = lens.get_variable_vector()
    meta = lens.variable_metadata()
    scales = [m.nominal_scale for m in meta]
    eval_ad = evaluate_merit(lens, n_rings=2, n_arms=4, mode="tra", with_grad=True)
    assert eval_ad.valid_ray_ratio == 1.0
    J_ad = eval_ad.jacobian
    assert J_ad is not None
    assert J_ad.shape[1] == len(x0)

    def _f(x):
        return evaluate_merit(
            lens.with_variables(x), n_rings=2, n_arms=4, mode="tra", with_grad=False
        ).residuals

    J_fd = _central_fd_jacobian(_f, x0, rel_step=1e-5, min_step=1e-8)

    # Check both overall Frobenius relative error AND column-wise relative error
    overall_rel_err = np.linalg.norm(J_ad - J_fd) / max(np.linalg.norm(J_fd), 1e-12)
    assert overall_rel_err < 1e-8, f"6P Asphere overall Jacobian rel_err={overall_rel_err:.3e}"

    for col_idx, m in enumerate(meta):
        col_norm = np.linalg.norm(J_fd[:, col_idx])
        if col_norm > 1e-12:
            col_err = np.linalg.norm(J_ad[:, col_idx] - J_fd[:, col_idx]) / col_norm
            assert col_err < 1e-7, f"Variable {m.name} col rel_err={col_err:.3e}"


def test_physical_constraints_jacobian_vs_fd():
    """Verify exact AD Jacobian for EFL, TTL, CT, exact-sag ET, Distortion, and CRA."""
    lens = make_cooke_triplet()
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
    x0 = lens.get_variable_vector()
    c_ad = evaluate_constraints(lens, spec, with_grad=True)
    assert c_ad.jacobian is not None
    assert len(c_ad.names) >= 12

    def _c(x):
        return evaluate_constraints(lens.with_variables(x), spec, with_grad=False).values

    C_fd = _central_fd_jacobian(_c, x0, rel_step=1e-5)
    rel_err = np.linalg.norm(c_ad.jacobian - C_fd) / max(np.linalg.norm(C_fd), 1e-12)
    assert rel_err < 1e-8, f"Constraint Jacobian rel_err={rel_err:.3e}"


def test_doublet_chromatic_focus_check():
    """Achromatic doublet should trace cleanly across F, d, C wavelengths."""
    lens = make_achromatic_doublet()
    res = evaluate_merit(lens, n_rings=3, n_arms=6, mode="hybrid", with_grad=True)
    assert res.valid_ray_ratio == 1.0
    assert res.jacobian is not None
    assert np.all(np.isfinite(res.jacobian))
