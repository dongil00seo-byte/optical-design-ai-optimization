"""Standard optical lens benchmark presets for Phase 1-5 validation.

Includes:
- `make_singlet`: N-BK7 biconvex singlet (~50 mm EFL, f/5)
- `make_achromatic_doublet`: Fraunhofer cemented doublet (~100 mm EFL, f/5)
- `make_cooke_triplet`: Classic 50 mm f/4 Cooke Triplet (SK16 / F2 / SK16, 20 deg HFOV)
- `make_mobile_6p_asphere`: 6-element even-asphere smartphone camera lens (~4.5 mm EFL, F/2.0)
"""

from __future__ import annotations

from .lens_system import LensSystem, Surface, GLASS_CATALOG, WL_D_NM, WL_F_NM, WL_C_NM


def _surf(
    radius: float,
    thickness: float,
    glass: str = "AIR",
    semi_diameter: float = 10.0,
    is_stop: bool = False,
    conic: float = 0.0,
    asphere: dict[int, float] | None = None,
    var_c: bool = False,
    var_t: bool = False,
    var_k: bool = False,
    var_asp: list[int] | None = None,
) -> Surface:
    nd, vd = GLASS_CATALOG[glass]
    curv = 0.0 if radius == 0.0 or radius == float("inf") else 1.0 / radius
    return Surface(
        curvature=curv,
        thickness=thickness,
        nd=nd,
        vd=vd,
        glass_name=glass,
        conic=conic,
        asphere_coeffs=dict(asphere) if asphere else {},
        semi_diameter=semi_diameter,
        is_stop=is_stop,
        var_curvature=var_c,
        var_thickness=var_t,
        var_conic=var_k,
        var_asphere=list(var_asp) if var_asp else [],
    )


def make_singlet() -> LensSystem:
    """N-BK7 biconvex singlet (EFL ~ 50 mm, EPD = 10 mm, f/5)."""
    return LensSystem(
        name="NBK7_Singlet_50mm_f5",
        epd=10.0,
        wavelengths_nm=[WL_D_NM],
        wavelength_weights=[1.0],
        fields_deg=[0.0, 5.0],
        field_weights=[1.0, 1.0],
        surfaces=[
            _surf(50.0, 4.0, "N-BK7", semi_diameter=8.0, is_stop=True, var_c=True),
            _surf(-50.0, 47.7, "AIR", semi_diameter=8.0, var_c=True, var_t=True),
        ],
    )


def make_achromatic_doublet() -> LensSystem:
    """Classic Fraunhofer cemented achromatic doublet (EFL ~ 100 mm, f/5)."""
    return LensSystem(
        name="Achromatic_Doublet_100mm_f5",
        epd=20.0,
        wavelengths_nm=[WL_D_NM, WL_F_NM, WL_C_NM],
        wavelength_weights=[2.0, 1.0, 1.0],
        fields_deg=[0.0, 2.5, 5.0],
        field_weights=[1.0, 1.0, 1.0],
        surfaces=[
            _surf(61.5, 6.0, "N-BK7", semi_diameter=12.5, is_stop=True, var_c=True),
            _surf(-44.8, 3.0, "F2", semi_diameter=12.5, var_c=True),
            _surf(-132.5, 95.8, "AIR", semi_diameter=12.5, var_c=True, var_t=True),
        ],
    )


def make_cooke_triplet() -> LensSystem:
    """Classic 50 mm f/4 Cooke Triplet (SK16 / F2 / SK16, 20 deg half-FOV).

    Standard reference prescription widely used in CODE V & Kidger optical
    optimization benchmarks.
    """
    return LensSystem(
        name="Cooke_Triplet_50mm_f4",
        epd=12.5,
        wavelengths_nm=[WL_D_NM, WL_F_NM, WL_C_NM],
        wavelength_weights=[2.0, 1.0, 1.0],
        fields_deg=[0.0, 14.0, 20.0],
        field_weights=[1.0, 1.0, 1.0],
        surfaces=[
            _surf(22.01359, 3.25896, "SK16", semi_diameter=9.5, var_c=True, var_t=True),
            _surf(-435.76044, 6.00755, "AIR", semi_diameter=9.0, var_c=True, var_t=True),
            _surf(-22.21328, 0.99997, "F2", semi_diameter=6.5, var_c=True, var_t=True),
            _surf(20.29192, 4.75041, "AIR", semi_diameter=6.5, is_stop=True, var_c=True, var_t=True),
            _surf(79.68360, 2.95208, "SK16", semi_diameter=9.0, var_c=True, var_t=True),
            _surf(-18.39533, 42.20778, "AIR", semi_diameter=9.5, var_c=True, var_t=True),
        ],
    )


def make_mobile_6p_asphere() -> LensSystem:
    """Compact 6P plastic even-asphere smartphone camera lens (EFL ~ 4.5 mm, F/2.0).

    Designed specifically to exercise ill-conditioning across curvatures,
    thin air gaps, and high-order even-asphere coefficients (A4, A6, A8, A10).
    """
    return LensSystem(
        name="Mobile_6P_Asphere_F2",
        epd=2.25,
        wavelengths_nm=[WL_D_NM, WL_F_NM, WL_C_NM],
        wavelength_weights=[2.0, 1.0, 1.0],
        fields_deg=[0.0, 18.0, 30.0],
        field_weights=[1.0, 1.0, 1.0],
        surfaces=[
            # L1 (COP positive meniscus, Stop at front)
            _surf(2.25, 0.62, "COP", semi_diameter=1.30, is_stop=True,
                  conic=-0.15, asphere={4: 1.0e-3, 6: -1.5e-4, 8: 1.0e-5},
                  var_c=True, var_t=True, var_asp=[4, 6, 8]),
            _surf(7.20, 0.14, "AIR", semi_diameter=1.25,
                  asphere={4: -1.2e-3, 6: 2.0e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            # L2 (EP5000 negative flint)
            _surf(5.20, 0.30, "EP5000", semi_diameter=1.22,
                  asphere={4: -3.0e-3, 6: 3.5e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            _surf(2.85, 0.38, "AIR", semi_diameter=1.20,
                  asphere={4: -2.0e-3, 6: 1.5e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            # L3 (COP positive)
            _surf(7.00, 0.48, "COP", semi_diameter=1.40,
                  asphere={4: 1.5e-3, 6: -1.0e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            _surf(-5.80, 0.26, "AIR", semi_diameter=1.45,
                  asphere={4: 8.0e-4, 6: -6.0e-5},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            # L4 (OKP4 weak negative corrector)
            _surf(-4.60, 0.32, "OKP4", semi_diameter=1.60,
                  asphere={4: 1.8e-3, 6: -1.2e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            _surf(-6.80, 0.26, "AIR", semi_diameter=1.75,
                  asphere={4: -9.0e-4, 6: 8.0e-5},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            # L5 (COP strong positive gull-wing)
            _surf(3.85, 0.58, "COP", semi_diameter=2.10,
                  conic=-0.65, asphere={4: -2.5e-3, 6: 2.0e-4, 8: -8.0e-6},
                  var_c=True, var_t=True, var_asp=[4, 6, 8]),
            _surf(-5.80, 0.40, "AIR", semi_diameter=2.25,
                  asphere={4: -1.2e-3, 6: 1.0e-4},
                  var_c=True, var_t=True, var_asp=[4, 6]),
            # L6 (COP negative field flattener near image)
            _surf(-4.20, 0.42, "COP", semi_diameter=2.65,
                  conic=-0.90, asphere={4: 2.2e-3, 6: -2.0e-4, 8: 1.0e-5, 10: -2.5e-7},
                  var_c=True, var_t=True, var_asp=[4, 6, 8, 10]),
            _surf(3.80, 1.05, "AIR", semi_diameter=2.90,
                  conic=-1.20, asphere={4: -2.0e-3, 6: 1.8e-4, 8: -8.0e-6, 10: 2.0e-7},
                  var_c=True, var_t=True, var_asp=[4, 6, 8, 10]),
        ],
    )
