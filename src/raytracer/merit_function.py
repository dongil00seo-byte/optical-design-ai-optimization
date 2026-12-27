"""CODE V-style Differentiable Merit Function & Physical Constraints (float64).

Computes exact residual vector f(x), merit Phi(x) = 0.5 * ||f(x)||^2,
Jacobian J(x) = df/dx, and physical constraint vector c(x) with Jacobian C(x)
ready for Phase 2 KKT-DLS optimization and Phase 3 CODE V reverse engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .autodiff import DualArray, d_concatenate, raw_val
from .lens_system import LensSystem
from .diff_raytracer import (
    RayTraceResult,
    _build_surface_params,
    compute_paraxial,
    surface_sag,
    trace_system,
)


@dataclass
class MeritEvaluation:
    """Output of CODE V-style TRA/OPD merit evaluation."""

    merit: float                     # Phi(x) = 0.5 * sum(f_k^2)
    residuals: np.ndarray            # f(x) of shape (M,)
    jacobian: np.ndarray | None      # J(x) of shape (M, N)
    gradient: np.ndarray | None      # J^T f of shape (N,)
    rms_spot_um_by_field: list[float]
    mean_rms_spot_um: float
    valid_ray_ratio: float
    trace: RayTraceResult


@dataclass
class ConstraintSpec:
    """Physical optical design constraints (equality & inequality <= 0)."""

    efl_target: float | None = None
    bfl_target: float | None = None
    ttl_target: float | None = None
    ttl_max: float | None = None
    bfl_min: float | None = None
    ct_min_glass: float | None = None
    ct_max_glass: float | None = None
    ct_min_air: float | None = None
    et_min_glass: float | None = None
    et_min_air: float | None = None
    max_distortion_pct: float | None = None
    max_cra_deg: float | None = None


@dataclass
class ConstraintEvaluation:
    """Differentiable physical constraint values and Jacobian.

    Convention:
    - Equality constraints (`kind == "eq"`): satisfied when `val == 0`
    - Inequality constraints (`kind == "ineq"`): satisfied when `val <= 0`
    """

    names: list[str]
    kinds: list[str]                 # "eq" or "ineq"
    values: np.ndarray               # shape (K,)
    jacobian: np.ndarray | None      # shape (K, N)
    max_eq_violation: float
    max_ineq_violation: float


def evaluate_merit(
    lens: LensSystem,
    n_rings: int = 3,
    n_arms: int = 6,
    mode: str = "tra",
    reference: str = "chief",
    opd_weight: float = 0.01,
    with_grad: bool = True,
) -> MeritEvaluation:
    """Evaluate weighted transverse ray aberration (TRA) / OPD merit function.

    Args:
        lens: LensSystem prescription.
        n_rings, n_arms: Circular pupil grid sampling.
        mode: `"tra"` (CODE V default RMS spot), `"opd"`, or `"hybrid"`.
        reference: `"chief"` (reference wavelength chief ray) or `"centroid"`.
        opd_weight: Weight applied to OPD (in waves) when `mode` includes OPD.
        with_grad: Whether to compute exact Forward-Mode AD Jacobian J.
    """
    trace = trace_system(lens, n_rings=n_rings, n_arms=n_arms, with_grad=with_grad)

    n_fields = len(lens.fields_deg)
    n_wl = len(lens.wavelengths_nm)
    n_rays = trace.pupil_xy.shape[0]

    fw = np.asarray(lens.field_weights, dtype=np.float64)
    ww = np.asarray(lens.wavelength_weights, dtype=np.float64)
    fw = fw / np.sum(fw)
    ww = ww / np.sum(ww)

    # Combined normalized per-ray weight sqrt(w_f * w_wl / n_rays)
    w_grid = np.sqrt((fw[:, None, None] * ww[None, :, None]) / float(n_rays))
    w_grid = np.broadcast_to(w_grid, (n_fields, n_wl, n_rays))

    x_img = trace.x_img
    y_img = trace.y_img

    # Reference image point per field (polychromatic reference at primary wavelength chief ray)
    if reference == "chief":
        if isinstance(x_img, DualArray):
            x_ref = DualArray(x_img.val[:, 0:1, 0:1], x_img.jac[:, 0:1, 0:1, :])
            y_ref = DualArray(y_img.val[:, 0:1, 0:1], y_img.jac[:, 0:1, 0:1, :])
        else:
            x_ref = x_img[:, 0:1, 0:1]
            y_ref = y_img[:, 0:1, 0:1]
    elif reference == "centroid":
        # Weighted centroid across wavelengths & pupil per field
        w_wl_ray = (ww[None, :, None] / float(n_rays))
        if isinstance(x_img, DualArray):
            x_ref = (x_img * w_wl_ray).sum(axis=(1, 2), keepdims=True)
            y_ref = (y_img * w_wl_ray).sum(axis=(1, 2), keepdims=True)
        else:
            x_ref = np.sum(x_img * w_wl_ray, axis=(1, 2), keepdims=True)
            y_ref = np.sum(y_img * w_wl_ray, axis=(1, 2), keepdims=True)
    else:
        raise ValueError(f"Unknown reference mode: {reference!r}")

    dx_err = x_img - x_ref
    dy_err = y_img - y_ref

    # Field-wise polychromatic RMS spot radius in micrometers
    dx_v = raw_val(dx_err)
    dy_v = raw_val(dy_err)
    r2_v = dx_v * dx_v + dy_v * dy_v
    rms_spot_um_by_field: list[float] = []
    for f_idx in range(n_fields):
        # Weighted mean over wavelengths and rays
        w_f = ww[:, None] / float(n_rays)
        mean_r2 = float(np.sum(r2_v[f_idx] * w_f))
        rms_spot_um_by_field.append(np.sqrt(max(mean_r2, 0.0)) * 1000.0)

    residual_blocks = []
    if mode in ("tra", "hybrid"):
        rx = (dx_err * w_grid).reshape(-1)
        ry = (dy_err * w_grid).reshape(-1)
        residual_blocks.extend([rx, ry])
    if mode in ("opd", "hybrid"):
        scale = opd_weight if mode == "hybrid" else 1.0
        ropd = (trace.opd_waves * (w_grid * scale)).reshape(-1)
        residual_blocks.append(ropd)
    if not residual_blocks:
        raise ValueError(f"Unknown merit mode: {mode!r}")

    if isinstance(residual_blocks[0], DualArray):
        f_dual = d_concatenate(residual_blocks, axis=0)
        f_val = f_dual.val
        J = f_dual.jac
        grad = J.T @ f_val
    else:
        f_val = np.concatenate(residual_blocks, axis=0)
        J = None
        grad = None

    merit = float(0.5 * np.dot(f_val, f_val))
    valid_ratio = float(np.mean(trace.valid_mask))

    return MeritEvaluation(
        merit=merit,
        residuals=f_val,
        jacobian=J,
        gradient=grad,
        rms_spot_um_by_field=rms_spot_um_by_field,
        mean_rms_spot_um=float(np.mean(rms_spot_um_by_field)),
        valid_ray_ratio=valid_ratio,
        trace=trace,
    )


def evaluate_constraints(
    lens: LensSystem,
    spec: ConstraintSpec,
    with_grad: bool = True,
    trace: RayTraceResult | None = None,
) -> ConstraintEvaluation:
    """Evaluate differentiable optical design constraints and their Jacobian C(x)."""
    params, n_vars = _build_surface_params(lens, with_grad)
    need_raytrace = (spec.max_distortion_pct is not None) or (spec.max_cra_deg is not None)

    if trace is None and need_raytrace:
        # Only need chief ray (0, 0) across fields for distortion and CRA
        chief_only = np.zeros((1, 2), dtype=np.float64)
        trace = trace_system(lens, pupil_xy=chief_only, with_grad=with_grad)
        paraxial = trace.paraxial
    elif trace is not None:
        paraxial = trace.paraxial
    else:
        paraxial = compute_paraxial(lens, with_grad=with_grad, _params=(params, n_vars))

    names: list[str] = []
    kinds: list[str] = []
    entries: list[float | DualArray] = []

    def _add(name: str, kind: str, expr):
        names.append(name)
        kinds.append(kind)
        if with_grad and n_vars > 0 and not isinstance(expr, DualArray):
            expr = DualArray.constant(float(expr), n_vars)
        entries.append(expr)

    # 1. Paraxial equality & global inequality constraints
    if spec.efl_target is not None:
        _add("EFL_eq", "eq", paraxial.efl - float(spec.efl_target))
    if spec.bfl_target is not None:
        _add("BFL_eq", "eq", paraxial.bfl - float(spec.bfl_target))
    if spec.ttl_target is not None:
        _add("TTL_eq", "eq", paraxial.ttl - float(spec.ttl_target))
    if spec.ttl_max is not None:
        _add("TTL_max", "ineq", paraxial.ttl - float(spec.ttl_max))
    if spec.bfl_min is not None:
        _add("BFL_min", "ineq", float(spec.bfl_min) - paraxial.bfl)

    # 2. Center Thickness (CT) and Edge Thickness (ET) constraints per surface
    n_surf = len(params)
    for i, p in enumerate(params):
        surf = p["surf"]
        t_i = p["t"]
        is_last = (i == n_surf - 1)

        if surf.is_glass():
            if spec.ct_min_glass is not None:
                _add(f"CT_min_S{i+1}", "ineq", float(spec.ct_min_glass) - t_i)
            if spec.ct_max_glass is not None:
                _add(f"CT_max_S{i+1}", "ineq", t_i - float(spec.ct_max_glass))
        else:
            if not is_last and spec.ct_min_air is not None:
                _add(f"AIR_CT_min_S{i+1}", "ineq", float(spec.ct_min_air) - t_i)

        # Edge Thickness between surface i and surface i+1:
        # ET_i = t_i + z_{i+1}(R_edge) - z_i(R_edge)
        if not is_last:
            et_limit = spec.et_min_glass if surf.is_glass() else spec.et_min_air
            if et_limit is not None:
                p_next = params[i + 1]
                r_edge = min(surf.semi_diameter, p_next["surf"].semi_diameter)
                r2_edge = float(r_edge * r_edge)
                z_i, _ = surface_sag(r2_edge, p["c"], p["k"], p["asphere"])
                z_next, _ = surface_sag(r2_edge, p_next["c"], p_next["k"], p_next["asphere"])
                et_i = t_i + z_next - z_i
                tag = "ET_min" if surf.is_glass() else "AIR_ET_min"
                _add(f"{tag}_S{i+1}", "ineq", float(et_limit) - et_i)

    # 3. Distortion & Chief Ray Angle (CRA) for off-axis fields at primary wavelength
    if trace is not None and (spec.max_distortion_pct is not None or spec.max_cra_deg is not None):
        for f_idx, f_deg in enumerate(lens.fields_deg):
            if abs(f_deg) < 1e-9:
                continue
            if spec.max_distortion_pct is not None:
                y_real = trace.y_img[f_idx, 0, 0]
                y_parax = paraxial.paraxial_image_heights[f_idx]
                dist_pct = ((y_real - y_parax) / y_parax) * 100.0
                abs_dist = dist_pct.abs() if isinstance(dist_pct, DualArray) else abs(float(dist_pct))
                _add(f"DIST_F{f_idx+1}", "ineq", abs_dist - float(spec.max_distortion_pct))

            if spec.max_cra_deg is not None:
                dy_c = trace.dy_img[f_idx, 0, 0]
                dz_c = trace.dz_img[f_idx, 0, 0]
                ratio = dy_c / dz_c
                cra_rad = ratio.arctan() if isinstance(ratio, DualArray) else float(np.arctan(ratio))
                cra_deg = cra_rad * (180.0 / np.pi)
                abs_cra = cra_deg.abs() if isinstance(cra_deg, DualArray) else abs(float(cra_deg))
                _add(f"CRA_F{f_idx+1}", "ineq", abs_cra - float(spec.max_cra_deg))

    if not entries:
        return ConstraintEvaluation(
            names=[],
            kinds=[],
            values=np.zeros((0,), dtype=np.float64),
            jacobian=np.zeros((0, n_vars), dtype=np.float64) if with_grad else None,
            max_eq_violation=0.0,
            max_ineq_violation=0.0,
        )

    if with_grad and n_vars > 0:
        vals = np.asarray([float(e.val) for e in entries], dtype=np.float64)
        jac = np.vstack([e.jac.reshape(1, n_vars) for e in entries])
    else:
        vals = np.asarray([float(raw_val(e)) for e in entries], dtype=np.float64)
        jac = None

    eq_viol = [abs(v) for v, k in zip(vals, kinds) if k == "eq"]
    ineq_viol = [max(0.0, v) for v, k in zip(vals, kinds) if k == "ineq"]

    return ConstraintEvaluation(
        names=names,
        kinds=kinds,
        values=vals,
        jacobian=jac,
        max_eq_violation=max(eq_viol) if eq_viol else 0.0,
        max_ineq_violation=max(ineq_viol) if ineq_viol else 0.0,
    )
