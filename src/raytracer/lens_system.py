"""Optical surface, glass dispersion, LensSystem, and CODE V `.seq` I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import numpy as np

# Standard optical wavelengths in nanometers
WL_F_NM = 486.1327
WL_D_NM = 587.5618
WL_C_NM = 656.2725

# Built-in reference optical glass & plastic catalog: name -> (nd, vd)
GLASS_CATALOG: dict[str, tuple[float, float]] = {
    "AIR": (1.0, 0.0),
    "N-BK7": (1.51680, 64.17),
    "NBK7": (1.51680, 64.17),
    "BK7": (1.51680, 64.17),
    "SK16": (1.62041, 60.32),
    "N-SK16": (1.62041, 60.32),
    "SK4": (1.61272, 58.63),
    "F2": (1.62004, 36.37),
    "N-F2": (1.62004, 36.37),
    "SF2": (1.64769, 33.85),
    "SF11": (1.78472, 25.76),
    "N-SF11": (1.78472, 25.76),
    "LAK9": (1.69100, 54.71),
    "LAFN2": (1.74400, 44.77),
    "N-LAK9": (1.69100, 54.71),
    # Optical plastics commonly used in 6P smartphone lenses
    "PMMA": (1.49176, 57.44),
    "COP": (1.53480, 55.66),      # ZEONEX / APL5014DP-like
    "ZEONEX": (1.53480, 55.66),
    "PC": (1.58547, 29.91),       # Polycarbonate
    "OKP4": (1.60700, 27.00),     # High-index optical polyester
    "EP5000": (1.63550, 23.90),   # High-index smartphone lens resin
    "EP7000": (1.66100, 20.40),
}

# CODE V even asphere coefficient letter mapping
CODEV_ASP_MAP = {
    "A": 4,
    "B": 6,
    "C": 8,
    "D": 10,
    "E": 12,
    "F": 14,
    "G": 16,
}
ASP_ORDER_TO_CODEV = {v: k for k, v in CODEV_ASP_MAP.items()}


def parse_codev_glass(token: str) -> tuple[str, float, float]:
    """Resolve a CODE V glass token into (glass_name, nd, vd).

    Supports:
    - Named catalog glasses (e.g., `SK16`, `F2`, `N-BK7`, `SK16_SCHOTT`)
    - CODE V 6-digit glass codes `nnnvvv` (e.g., `620603` -> nd=1.620, vd=60.3)
    - CODE V `nnn.vvv` model glass format (e.g., `620.603`)
    """
    clean = token.strip().upper().strip("'\"")
    if not clean or clean == "AIR":
        return ("AIR", 1.0, 0.0)

    base = clean.split("_")[0]
    if base in GLASS_CATALOG:
        nd, vd = GLASS_CATALOG[base]
        return (base, nd, vd)

    # 6-digit glass code e.g. 517642 or 620.603
    m_dot = re.fullmatch(r"(\d{3})\.(\d{2,3})", clean)
    if m_dot:
        nd = 1.0 + int(m_dot.group(1)) / 1000.0
        vd = int(m_dot.group(2)) / 10.0
        return (clean, nd, vd)

    m_six = re.fullmatch(r"(\d{3})(\d{3})", clean)
    if m_six:
        nd = 1.0 + int(m_six.group(1)) / 1000.0
        vd = int(m_six.group(2)) / 10.0
        return (clean, nd, vd)

    raise ValueError(f"Unknown optical glass token: {token!r}")


def glass_index(nd: float, vd: float, wavelength_nm: float) -> float:
    """Compute refractive index n(lambda) via 2-term Cauchy-Abbe model.

    Exact at F (486.13 nm), d (587.56 nm), and C (656.27 nm) lines:
        n(lambda) = A + B / lambda^2
    """
    if abs(nd - 1.0) < 1e-12 or vd <= 0.0:
        return float(nd)
    inv_f2 = 1.0 / (WL_F_NM ** 2)
    inv_c2 = 1.0 / (WL_C_NM ** 2)
    inv_d2 = 1.0 / (WL_D_NM ** 2)
    b_coeff = ((nd - 1.0) / vd) / (inv_f2 - inv_c2)
    a_coeff = nd - b_coeff * inv_d2
    return float(a_coeff + b_coeff / (wavelength_nm ** 2))


@dataclass
class Surface:
    """Sequential rotationally symmetric optical surface (spherical or even asphere)."""

    curvature: float = 0.0          # c = 1 / R [1/mm]
    thickness: float = 0.0          # axial distance to next surface [mm]
    nd: float = 1.0                 # refractive index after this surface at d-line
    vd: float = 0.0                 # Abbe number (0 for air)
    glass_name: str = "AIR"
    conic: float = 0.0              # conic constant k
    asphere_coeffs: dict[int, float] = field(default_factory=dict)  # {4: A4, 6: A6, ...}
    semi_diameter: float = 10.0     # clear aperture radius [mm]
    is_stop: bool = False
    label: str = ""
    # Optimization variable flags (matching CODE V CCY/THC/K/A..G)
    var_curvature: bool = False
    var_thickness: bool = False
    var_conic: bool = False
    var_asphere: list[int] = field(default_factory=list)

    @property
    def radius(self) -> float:
        if abs(self.curvature) < 1e-15:
            return float("inf")
        return 1.0 / self.curvature

    @radius.setter
    def radius(self, r: float) -> None:
        if np.isinf(r) or abs(r) > 1e15:
            self.curvature = 0.0
        else:
            self.curvature = 1.0 / float(r)

    def n_at(self, wavelength_nm: float) -> float:
        return glass_index(self.nd, self.vd, wavelength_nm)

    def is_glass(self) -> bool:
        return abs(self.nd - 1.0) > 1e-9

    def is_aspheric(self) -> bool:
        return abs(self.conic) > 1e-15 or any(abs(v) > 0.0 for v in self.asphere_coeffs.values())

    def clone(self) -> "Surface":
        return Surface(
            curvature=float(self.curvature),
            thickness=float(self.thickness),
            nd=float(self.nd),
            vd=float(self.vd),
            glass_name=self.glass_name,
            conic=float(self.conic),
            asphere_coeffs={int(k): float(v) for k, v in self.asphere_coeffs.items()},
            semi_diameter=float(self.semi_diameter),
            is_stop=bool(self.is_stop),
            label=self.label,
            var_curvature=bool(self.var_curvature),
            var_thickness=bool(self.var_thickness),
            var_conic=bool(self.var_conic),
            var_asphere=list(self.var_asphere),
        )


@dataclass
class VariableMeta:
    """Metadata describing one active optimization variable."""

    index: int
    surface_idx: int
    kind: str        # "curvature" | "thickness" | "conic" | "asphere_A4" ...
    name: str
    order: int | None = None
    nominal_scale: float = 1.0


@dataclass
class LensSystem:
    """Sequential optical lens prescription compatible with CODE V `.seq`."""

    name: str
    surfaces: list[Surface]  # S1 .. S_K (optical surfaces; image plane is after S_K thickness)
    epd: float = 12.5        # Entrance Pupil Diameter [mm]
    wavelengths_nm: list[float] = field(default_factory=lambda: [WL_D_NM, WL_F_NM, WL_C_NM])
    wavelength_weights: list[float] = field(default_factory=lambda: [2.0, 1.0, 1.0])
    fields_deg: list[float] = field(default_factory=lambda: [0.0, 14.0, 20.0])
    field_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    image_curvature: float = 0.0
    image_semi_diameter: float = 20.0

    @property
    def stop_index(self) -> int:
        for i, s in enumerate(self.surfaces):
            if s.is_stop:
                return i
        return 0

    def clone(self) -> "LensSystem":
        return LensSystem(
            name=self.name,
            surfaces=[s.clone() for s in self.surfaces],
            epd=float(self.epd),
            wavelengths_nm=list(self.wavelengths_nm),
            wavelength_weights=list(self.wavelength_weights),
            fields_deg=list(self.fields_deg),
            field_weights=list(self.field_weights),
            image_curvature=float(self.image_curvature),
            image_semi_diameter=float(self.image_semi_diameter),
        )

    def variable_metadata(self) -> list[VariableMeta]:
        meta: list[VariableMeta] = []
        idx = 0
        for s_idx, surf in enumerate(self.surfaces):
            s_num = s_idx + 1
            if surf.var_curvature:
                meta.append(VariableMeta(idx, s_idx, "curvature", f"S{s_num}_c", nominal_scale=1e-2))
                idx += 1
            if surf.var_thickness:
                meta.append(VariableMeta(idx, s_idx, "thickness", f"S{s_num}_t", nominal_scale=1.0))
                idx += 1
            if surf.var_conic:
                meta.append(VariableMeta(idx, s_idx, "conic", f"S{s_num}_k", nominal_scale=1.0))
                idx += 1
            for order in sorted(surf.var_asphere):
                scale = 10.0 ** (-(order - 1))
                meta.append(
                    VariableMeta(
                        idx, s_idx, f"asphere_A{order}", f"S{s_num}_A{order}",
                        order=order, nominal_scale=scale,
                    )
                )
                idx += 1
        return meta

    def get_variable_vector(self) -> np.ndarray:
        vals: list[float] = []
        for m in self.variable_metadata():
            surf = self.surfaces[m.surface_idx]
            if m.kind == "curvature":
                vals.append(surf.curvature)
            elif m.kind == "thickness":
                vals.append(surf.thickness)
            elif m.kind == "conic":
                vals.append(surf.conic)
            elif m.kind.startswith("asphere_A") and m.order is not None:
                vals.append(surf.asphere_coeffs.get(m.order, 0.0))
        return np.asarray(vals, dtype=np.float64)

    def set_variable_vector(self, x: np.ndarray) -> None:
        x_arr = np.asarray(x, dtype=np.float64)
        meta = self.variable_metadata()
        if x_arr.shape != (len(meta),):
            raise ValueError(f"Expected variable vector of shape ({len(meta)},), got {x_arr.shape}")
        for val, m in zip(x_arr, meta):
            surf = self.surfaces[m.surface_idx]
            if m.kind == "curvature":
                surf.curvature = float(val)
            elif m.kind == "thickness":
                surf.thickness = float(val)
            elif m.kind == "conic":
                surf.conic = float(val)
            elif m.kind.startswith("asphere_A") and m.order is not None:
                surf.asphere_coeffs[m.order] = float(val)

    def with_variables(self, x: np.ndarray) -> "LensSystem":
        copy = self.clone()
        copy.set_variable_vector(x)
        return copy

    def to_seq_string(self) -> str:
        """Export prescription to CODE V `.seq` format."""
        lines: list[str] = [
            f"! Exported by Optical Design AI Optimization (Phase 1)",
            "RDM; LEN",
            f"TITLE '{self.name}'",
            f"EPD {self.epd:.8g}",
            "DIM M",
            "WL " + " ".join(f"{wl:.4f}" for wl in self.wavelengths_nm),
            "WTW " + " ".join(f"{w:.4g}" for w in self.wavelength_weights),
            "YAN " + " ".join(f"{f:.6g}" for f in self.fields_deg),
            "WTF " + " ".join(f"{w:.4g}" for w in self.field_weights),
            "SO 0.0 0.1E+11",
        ]
        for surf in self.surfaces:
            r_str = "0.0" if abs(surf.curvature) < 1e-15 else f"{1.0 / surf.curvature:.10g}"
            t_str = f"{surf.thickness:.10g}"
            if surf.is_glass():
                glass_tok = surf.glass_name if surf.glass_name != "AIR" else f"{int(round((surf.nd-1)*1000)):03d}{int(round(surf.vd*10)):03d}"
                lines.append(f"S {r_str} {t_str} {glass_tok}")
            else:
                lines.append(f"S {r_str} {t_str}")
            if surf.is_stop:
                lines.append("  STO")
            if surf.is_aspheric():
                lines.append("  ASP")
                if abs(surf.conic) > 1e-15:
                    lines.append(f"  K {surf.conic:.10g}")
                for order in sorted(surf.asphere_coeffs.keys()):
                    letter = ASP_ORDER_TO_CODEV.get(order)
                    coeff = surf.asphere_coeffs[order]
                    if letter and abs(coeff) > 0.0:
                        lines.append(f"  {letter} {coeff:.12e}")
            if surf.var_curvature:
                lines.append("  CCY 0")
            if surf.var_thickness:
                lines.append("  THC 0")
            if surf.var_conic:
                lines.append("  KC 0")
            for order in sorted(surf.var_asphere):
                letter = ASP_ORDER_TO_CODEV.get(order)
                if letter:
                    lines.append(f"  {letter}C 0")
            if surf.semi_diameter > 0:
                lines.append(f"  CIR {surf.semi_diameter:.6g}")
        img_r = "0.0" if abs(self.image_curvature) < 1e-15 else f"{1.0 / self.image_curvature:.10g}"
        lines.append(f"SI {img_r} 0.0")
        lines.append("GO")
        return "\n".join(lines) + "\n"

    def to_seq_file(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_seq_string(), encoding="utf-8")
        return p

    @classmethod
    def from_seq_string(cls, text: str, default_name: str = "Imported_CODEV_Lens") -> "LensSystem":
        """Parse a standard CODE V `.seq` prescription string into a LensSystem."""
        name = default_name
        epd = 10.0
        wavelengths: list[float] = [WL_D_NM]
        wl_weights: list[float] = [1.0]
        fields: list[float] = [0.0]
        field_weights: list[float] = [1.0]
        surfaces: list[Surface] = []
        image_curvature = 0.0
        in_image = False

        # Split lines and strip CODE V `!` comments
        raw_lines = text.splitlines()
        for raw_line in raw_lines:
            line = raw_line.split("!", 1)[0].strip()
            if not line:
                continue
            # Support semicolon-separated commands on one line
            for stmt in [s.strip() for s in line.split(";") if s.strip()]:
                tokens = stmt.split()
                cmd = tokens[0].upper()

                if cmd == "TITLE":
                    rest = stmt[5:].strip().strip("'\"")
                    if rest:
                        name = rest
                elif cmd == "EPD" and len(tokens) >= 2:
                    epd = float(tokens[1])
                elif cmd == "WL":
                    wavelengths = [float(t) for t in tokens[1:]]
                    wl_weights = [1.0] * len(wavelengths)
                elif cmd == "WTW":
                    wl_weights = [float(t) for t in tokens[1:]]
                elif cmd == "YAN":
                    fields = [float(t) for t in tokens[1:]]
                    field_weights = [1.0] * len(fields)
                elif cmd == "WTF":
                    field_weights = [float(t) for t in tokens[1:]]
                elif cmd == "SO":
                    in_image = False
                elif cmd == "S" and len(tokens) >= 3:
                    in_image = False
                    r_val = float(tokens[1])
                    t_val = float(tokens[2])
                    curv = 0.0 if abs(r_val) < 1e-15 else 1.0 / r_val
                    if len(tokens) >= 4:
                        g_name, nd, vd = parse_codev_glass(tokens[3])
                    else:
                        g_name, nd, vd = ("AIR", 1.0, 0.0)
                    surfaces.append(
                        Surface(
                            curvature=curv,
                            thickness=t_val,
                            nd=nd,
                            vd=vd,
                            glass_name=g_name,
                        )
                    )
                elif cmd == "SI":
                    in_image = True
                    if len(tokens) >= 2:
                        r_val = float(tokens[1])
                        image_curvature = 0.0 if abs(r_val) < 1e-15 else 1.0 / r_val
                elif not in_image and surfaces:
                    cur = surfaces[-1]
                    if cmd == "STO":
                        cur.is_stop = True
                    elif cmd == "K" and len(tokens) >= 2:
                        cur.conic = float(tokens[1])
                    elif cmd in CODEV_ASP_MAP and len(tokens) >= 2:
                        cur.asphere_coeffs[CODEV_ASP_MAP[cmd]] = float(tokens[1])
                    elif cmd == "CCY" and len(tokens) >= 2:
                        cur.var_curvature = (int(float(tokens[1])) == 0)
                    elif cmd == "THC" and len(tokens) >= 2:
                        cur.var_thickness = (int(float(tokens[1])) == 0)
                    elif cmd == "KC" and len(tokens) >= 2:
                        cur.var_conic = (int(float(tokens[1])) == 0)
                    elif len(cmd) == 2 and cmd[1] == "C" and cmd[0] in CODEV_ASP_MAP and len(tokens) >= 2:
                        order = CODEV_ASP_MAP[cmd[0]]
                        if int(float(tokens[1])) == 0 and order not in cur.var_asphere:
                            cur.var_asphere.append(order)
                    elif cmd == "CIR" and len(tokens) >= 2:
                        cur.semi_diameter = float(tokens[1])

        if len(wl_weights) != len(wavelengths):
            wl_weights = [1.0] * len(wavelengths)
        if len(field_weights) != len(fields):
            field_weights = [1.0] * len(fields)

        return cls(
            name=name,
            surfaces=surfaces,
            epd=epd,
            wavelengths_nm=wavelengths,
            wavelength_weights=wl_weights,
            fields_deg=fields,
            field_weights=field_weights,
            image_curvature=image_curvature,
        )

    @classmethod
    def from_seq_file(cls, path: str | Path) -> "LensSystem":
        p = Path(path)
        return cls.from_seq_string(p.read_text(encoding="utf-8"), default_name=p.stem)
