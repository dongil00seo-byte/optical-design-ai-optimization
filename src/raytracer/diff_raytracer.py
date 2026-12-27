"""Differentiable 3D Sequential Ray Tracer & Paraxial Optics Engine (float64).

Supports both fast value-only evaluation and exact machine-precision Forward-Mode
Automatic Differentiation (`DualArray`) via Implicit Function Theorem (IFT) for
spherical and high-order even-asphere optical surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .autodiff import DualArray, d_sqrt, d_where, raw_val
from .lens_system import LensSystem, Surface, glass_index


@dataclass
class ParaxialResult:
    """Paraxial optical properties (values or DualArrays)."""

    efl: float | DualArray
    bfl: float | DualArray
    epp: float | DualArray        # Entrance Pupil Position relative to S1 vertex [mm]
    ttl: float | DualArray        # Total Track Length from S1 to Image Plane [mm]
    f_number: float | DualArray
    paraxial_image_heights: list[float | DualArray]


@dataclass
class RayTraceResult:
    """Output of full 3D sequential ray tracing across fields, wavelengths, and pupil."""

    x_img: np.ndarray | DualArray       # shape: (n_fields, n_wl, n_rays)
    y_img: np.ndarray | DualArray
    dx_img: np.ndarray | DualArray
    dy_img: np.ndarray | DualArray
    dz_img: np.ndarray | DualArray
    opl: np.ndarray | DualArray         # optical path length [mm]
    opd_waves: np.ndarray | DualArray   # OPD relative to chief ray [waves]
    valid_mask: np.ndarray              # bool mask of shape (n_fields, n_wl, n_rays)
    paraxial: ParaxialResult
    pupil_xy: np.ndarray                # normalized pupil coords (n_rays, 2), index 0 = chief ray


def _build_surface_params(lens: LensSystem, with_grad: bool):
    """Build per-surface parameter dictionaries as floats or DualArrays."""
    meta = lens.variable_metadata()
    n_vars = len(meta)
    var_lookup: dict[tuple[int, str], int] = {}
    for m in meta:
        var_lookup[(m.surface_idx, m.kind)] = m.index

    params = []
    for s_idx, surf in enumerate(lens.surfaces):
        def _param(val: float, kind: str):
            if not with_grad or n_vars == 0:
                return float(val)
            v_idx = var_lookup.get((s_idx, kind))
            if v_idx is not None:
                return DualArray.variable(val, v_idx, n_vars)
            return DualArray.constant(val, n_vars)

        asp_dict = {}
        all_orders = sorted(set(surf.asphere_coeffs.keys()) | set(surf.var_asphere))
        for order in all_orders:
            asp_dict[order] = _param(surf.asphere_coeffs.get(order, 0.0), f"asphere_A{order}")

        params.append(
            {
                "c": _param(surf.curvature, "curvature"),
                "t": _param(surf.thickness, "thickness"),
                "k": _param(surf.conic, "conic"),
                "asphere": asp_dict,
                "surf": surf,
            }
        )
    return params, n_vars


def surface_sag(r2, c, k=0.0, asphere: dict | None = None):
    """Evaluate even-asphere sag z(r^2) for either float64 arrays or DualArrays.

    CODE V convention:
        z(r^2) = c * r^2 / (1 + sqrt(1 - (1 + k) * c^2 * r^2)) + sum_m A_m * (r^2)^(m/2)
    """
    radicand = 1.0 - (1.0 + k) * (c * c) * r2
    root = d_sqrt(radicand, eps=1e-18)
    z = (c * r2) / (1.0 + root)
    if asphere:
        for order, coeff in asphere.items():
            half_pow = order // 2
            z = z + coeff * (r2 ** half_pow)
    return z, radicand


def _surface_sag_and_g_val(
    r2: np.ndarray,
    c: float,
    k: float,
    asphere_vals: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure float64 sag z(r^2), slope factor g = 2*dz/d(r^2), and conic radicand."""
    radicand = 1.0 - (1.0 + k) * (c * c) * r2
    safe_rad = np.maximum(radicand, 1e-18)
    root = np.sqrt(safe_rad)
    z = (c * r2) / (1.0 + root)
    g = c / root
    for order, coeff in asphere_vals.items():
        if coeff == 0.0:
            continue
        half_pow = order // 2
        z = z + coeff * np.power(r2, half_pow)
        g = g + (order * coeff) * np.power(r2, half_pow - 1)
    return z, g, radicand


def _surface_g_dual(r2, c, k, asphere: dict):
    """Differentiable slope factor g = 2 * dz/d(r^2) for surface normal computation."""
    radicand = 1.0 - (1.0 + k) * (c * c) * r2
    root = d_sqrt(radicand, eps=1e-18)
    g = c / root
    if asphere:
        for order, coeff in asphere.items():
            half_pow = order // 2
            g = g + (order * coeff) * (r2 ** (half_pow - 1))
    return g


def compute_paraxial(
    lens: LensSystem,
    wavelength_nm: float | None = None,
    with_grad: bool = False,
    _params=None,
) -> ParaxialResult:
    """Compute exact differentiable paraxial properties (EFL, BFL, EPP, TTL)."""
    wl = lens.wavelengths_nm[0] if wavelength_nm is None else wavelength_nm
    if _params is None:
        params, n_vars = _build_surface_params(lens, with_grad)
    else:
        params, n_vars = _params

    def _const(v: float):
        return DualArray.constant(v, n_vars) if (with_grad and n_vars > 0) else float(v)

    # Trace two basis paraxial rays:
    # Ray A: y1 = 1, u0 = 0 (parallel marginal ray -> EFL, BFL)
    # Ray B: y1 = 0, u0 = 1 (angle ray -> combined with Ray A for exact EPP)
    ya, ua = _const(1.0), _const(0.0)
    yb, ub = _const(0.0), _const(1.0)
    stop_idx = lens.stop_index
    ya_stop = ya
    yb_stop = yb

    n_prev = 1.0
    ttl = _const(0.0)
    for idx, p in enumerate(params):
        if idx == stop_idx:
            ya_stop = ya
            yb_stop = yb
        surf: Surface = p["surf"]
        c = p["c"]
        t = p["t"]
        n_next = surf.n_at(wl)

        # Paraxial refraction: n' u' = n u - (n' - n) c y
        ua = (n_prev * ua - (n_next - n_prev) * c * ya) / n_next
        ub = (n_prev * ub - (n_next - n_prev) * c * yb) / n_next

        ttl = ttl + t
        # Transfer to next surface (for last surface, keep ya at last surface for BFL)
        if idx < len(params) - 1:
            ya = ya + t * ua
            yb = yb + t * ub
        n_prev = n_next

    efl = -1.0 / ua
    bfl = -ya / ua
    epp = yb_stop / ya_stop
    f_number = efl / float(lens.epd)
    img_heights = [efl * float(np.tan(np.deg2rad(f))) for f in lens.fields_deg]

    return ParaxialResult(
        efl=efl,
        bfl=bfl,
        epp=epp,
        ttl=ttl,
        f_number=f_number,
        paraxial_image_heights=img_heights,
    )


def sample_pupil_grid(n_rings: int = 3, n_arms: int = 6) -> np.ndarray:
    """Generate a normalized circular pupil grid (radius <= 1).

    Index 0 is guaranteed to be the chief ray `(0.0, 0.0)`.
    Uses Gauss-like radial ring spacing `sqrt((r + 0.5) / n_rings)` for equal-area
    weighting across the entrance pupil.
    """
    pts = [(0.0, 0.0)]
    for r_idx in range(n_rings):
        rho = np.sqrt((r_idx + 0.5) / n_rings)
        for a_idx in range(n_arms):
            theta = 2.0 * np.pi * a_idx / n_arms
            pts.append((rho * np.cos(theta), rho * np.sin(theta)))
    return np.asarray(pts, dtype=np.float64)


def _intersect_surface(x, y, z, dx, dy, dz, c, k, asphere, valid_mask: np.ndarray):
    """Intersect rays with an even-asphere surface and apply exact IFT for DualArray."""
    is_dual = isinstance(x, DualArray) or isinstance(c, DualArray) or isinstance(k, DualArray) or any(
        isinstance(v, DualArray) for v in asphere.values()
    )

    x_v = raw_val(x)
    y_v = raw_val(y)
    z_v = raw_val(z)
    dx_v = raw_val(dx)
    dy_v = raw_val(dy)
    dz_v = raw_val(dz)
    c_v = float(raw_val(c))
    k_v = float(raw_val(k))
    asp_v = {order: float(raw_val(coeff)) for order, coeff in asphere.items()}

    # Initial guess: flat plane z = 0 intersection
    safe_dz = np.where(np.abs(dz_v) > 1e-12, dz_v, 1e-12)
    t_v = -z_v / safe_dz

    # Refine initial guess using exact quadratic spherical intersection when |c| > 0
    if abs(c_v) > 1e-12:
        x0 = x_v + t_v * dx_v
        y0 = y_v + t_v * dy_v
        # Distance from vertex plane (z=0): solve c*(x^2+y^2+z^2) - 2*z = 0
        # For a ray at (x0, y0, 0): A*dt^2 + B*dt + C = 0
        # A = c, B = 2*(c*(x0*dx + y0*dy) - dz), C = c*(x0^2 + y0^2)
        a_q = c_v
        b_q = 2.0 * (c_v * (x0 * dx_v + y0 * dy_v) - dz_v)
        c_q = c_v * (x0 * x0 + y0 * y0)
        disc = b_q * b_q - 4.0 * a_q * c_q
        good_q = disc >= 0.0
        # Use numerically stable root closest to 0: dt = 2*C / (-B + sqrt(disc))
        denom = np.where(good_q, -b_q + np.sqrt(np.maximum(disc, 0.0)), 1.0)
        denom = np.where(np.abs(denom) > 1e-15, denom, 1.0)
        dt_q = np.where(good_q, (2.0 * c_q) / denom, 0.0)
        t_v = t_v + dt_q

    # Damped Newton-Raphson iterations in pure float64 for exact aspheric intersection
    for _ in range(30):
        px = x_v + t_v * dx_v
        py = y_v + t_v * dy_v
        pz = z_v + t_v * dz_v
        r2 = px * px + py * py
        sag, g, radicand = _surface_sag_and_g_val(r2, c_v, k_v, asp_v)
        f_val = pz - sag
        df_dt = dz_v - g * (px * dx_v + py * dy_v)
        safe_df = np.where(np.abs(df_dt) > 1e-12, df_dt, 1e-12)
        step = np.clip(f_val / safe_df, -50.0, 50.0)
        t_v = t_v - step
        if np.max(np.abs(f_val[valid_mask])) < 1e-14 if np.any(valid_mask) else True:
            break

    # Final convergence & domain validity check
    px = x_v + t_v * dx_v
    py = y_v + t_v * dy_v
    pz = z_v + t_v * dz_v
    r2 = px * px + py * py
    sag_final, g_final, rad_final = _surface_sag_and_g_val(r2, c_v, k_v, asp_v)
    res_final = np.abs(pz - sag_final)
    new_valid = valid_mask & (rad_final > 1e-12) & (res_final < 1e-8)

    if not is_dual:
        return t_v, x_v + t_v * dx_v, y_v + t_v * dy_v, z_v + t_v * dz_v, new_valid

    # Exact Implicit Function Theorem (IFT) step for DualArray:
    # t_dual = t* - F_dual(t*) / F'(t*)_val
    px_d = x + t_v * dx
    py_d = y + t_v * dy
    pz_d = z + t_v * dz
    r2_d = px_d * px_d + py_d * py_d
    sag_d, _ = surface_sag(r2_d, c, k, asphere)
    f_dual = pz_d - sag_d
    df_dt_val = dz_v - g_final * (px * dx_v + py * dy_v)
    safe_df_val = np.where(np.abs(df_dt_val) > 1e-12, df_dt_val, 1e-12)
    t_dual = t_v - f_dual / safe_df_val

    x_hit = x + t_dual * dx
    y_hit = y + t_dual * dy
    z_hit = z + t_dual * dz
    return t_dual, x_hit, y_hit, z_hit, new_valid


def trace_system(
    lens: LensSystem,
    pupil_xy: np.ndarray | None = None,
    n_rings: int = 3,
    n_arms: int = 6,
    with_grad: bool = False,
) -> RayTraceResult:
    """Trace rays across all (fields, wavelengths, pupil points) in float64.

    Args:
        lens: LensSystem prescription.
        pupil_xy: Optional normalized pupil coordinates `(n_rays, 2)`. Index 0
            must be the chief ray `(0, 0)`. If None, generated via `sample_pupil_grid`.
        n_rings, n_arms: Pupil sampling parameters if `pupil_xy` is None.
        with_grad: If True, returns DualArrays carrying exact Jacobians wrt all
            active optimization variables in `lens`.
    """
    if pupil_xy is None:
        pupil_xy = sample_pupil_grid(n_rings=n_rings, n_arms=n_arms)
    pupil_xy = np.asarray(pupil_xy, dtype=np.float64)

    params, n_vars = _build_surface_params(lens, with_grad)
    paraxial = compute_paraxial(lens, with_grad=with_grad, _params=(params, n_vars))

    n_fields = len(lens.fields_deg)
    n_wl = len(lens.wavelengths_nm)
    n_rays = pupil_xy.shape[0]
    shape = (n_fields, n_wl, n_rays)

    ep_radius = 0.5 * float(lens.epd)
    xp = np.broadcast_to((pupil_xy[:, 0] * ep_radius)[None, None, :], shape).copy()
    yp = np.broadcast_to((pupil_xy[:, 1] * ep_radius)[None, None, :], shape).copy()

    field_rad = np.deg2rad(np.asarray(lens.fields_deg, dtype=np.float64))
    dx_arr = np.zeros(shape, dtype=np.float64)
    dy_arr = np.broadcast_to(np.sin(field_rad)[:, None, None], shape).copy()
    dz_arr = np.broadcast_to(np.cos(field_rad)[:, None, None], shape).copy()

    if with_grad and n_vars > 0:
        dx = DualArray.constant(dx_arr, n_vars)
        dy = DualArray.constant(dy_arr, n_vars)
        dz = DualArray.constant(dz_arr, n_vars)
        # Aim rays through Entrance Pupil located at z = epp
        epp = paraxial.epp
        x = DualArray.constant(xp, n_vars) - epp * (dx / dz)
        y = DualArray.constant(yp, n_vars) - epp * (dy / dz)
        z = DualArray.constant(np.zeros(shape, dtype=np.float64), n_vars)
        # Initial OPL from tilted wavefront plane passing through origin (0, 0, 0)
        opl = x * dx + y * dy
    else:
        dx, dy, dz = dx_arr, dy_arr, dz_arr
        epp = float(paraxial.epp)
        x = xp - epp * (dx / dz)
        y = yp - epp * (dy / dz)
        z = np.zeros(shape, dtype=np.float64)
        opl = x * dx + y * dy

    valid_mask = np.ones(shape, dtype=bool)
    n_prev = np.ones((1, n_wl, 1), dtype=np.float64)

    for p in params:
        surf: Surface = p["surf"]
        c = p["c"]
        t_thick = p["t"]
        k = p["k"]
        asphere = p["asphere"]

        # 1. Ray-surface intersection
        dist, x, y, z, valid_mask = _intersect_surface(
            x, y, z, dx, dy, dz, c, k, asphere, valid_mask
        )
        opl = opl + n_prev * dist

        # 2. Exact surface normal pointing in +z direction: n = (-g*x, -g*y, 1) / norm
        r2 = x * x + y * y
        g = _surface_g_dual(r2, c, k, asphere)
        nx_raw = -(g * x)
        ny_raw = -(g * y)
        inv_norm = 1.0 / d_sqrt(1.0 + g * g * r2, eps=1e-18)
        nx = nx_raw * inv_norm
        ny = ny_raw * inv_norm
        nz = inv_norm

        # 3. 3D Vector Snell's Law
        n_next = np.asarray(
            [surf.n_at(wl) for wl in lens.wavelengths_nm], dtype=np.float64
        )[None, :, None]
        eta = n_prev / n_next

        c1 = dx * nx + dy * ny + dz * nz
        c2_sq = 1.0 - (eta * eta) * (1.0 - c1 * c1)
        no_tir = raw_val(c2_sq) > 1e-12
        valid_mask = valid_mask & no_tir
        safe_c2_sq = d_where(no_tir, c2_sq, 1.0)
        c2 = d_sqrt(safe_c2_sq, eps=1e-12)

        # Same hemisphere normal convention (n_z > 0, d_z > 0 => c1 > 0)
        factor = c2 - eta * c1
        dx_new = eta * dx + factor * nx
        dy_new = eta * dy + factor * ny
        dz_new = eta * dz + factor * nz
        dx = d_where(no_tir, dx_new, dx)
        dy = d_where(no_tir, dy_new, dy)
        dz = d_where(no_tir, dz_new, dz)

        # 4. Transfer to next surface's local vertex frame
        z = z - t_thick
        n_prev = n_next

    # 5. Intersect final image plane (flat or curved)
    if abs(lens.image_curvature) < 1e-15:
        t_img = -z / dz
        x = x + t_img * dx
        y = y + t_img * dy
        z = z + t_img * dz
    else:
        t_img, x, y, z, valid_mask = _intersect_surface(
            x, y, z, dx, dy, dz, lens.image_curvature, 0.0, {}, valid_mask
        )
    opl = opl + n_prev * t_img

    # 6. Compute Wavefront OPD relative to chief ray (index 0) in waves
    wl_mm = (np.asarray(lens.wavelengths_nm, dtype=np.float64) * 1e-6)[None, :, None]
    if isinstance(opl, DualArray):
        chief_opl = DualArray(
            opl.val[:, :, 0:1],
            opl.jac[:, :, 0:1, :],
        )
        opd_waves = (opl - chief_opl) / wl_mm
    else:
        opd_waves = (opl - opl[:, :, 0:1]) / wl_mm

    return RayTraceResult(
        x_img=x,
        y_img=y,
        dx_img=dx,
        dy_img=dy,
        dz_img=dz,
        opl=opl,
        opd_waves=opd_waves,
        valid_mask=valid_mask,
        paraxial=paraxial,
        pupil_xy=pupil_xy,
    )
