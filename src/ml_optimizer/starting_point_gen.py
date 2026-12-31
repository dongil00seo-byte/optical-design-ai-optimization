"""Track B: Conditional Generative Starting-Point Proposer + Manifold Projection (float64).

Addresses the non-convexity of optical design landscapes by replacing blind
random restarts with a Conditional Variational Autoencoder (CVAE) trained in
`float64` over dimensionless optical prescriptions conditioned on target specs:

    cond = [log(EFL), log(F/#), HFOV / 45.0, TTL / EFL]

Workflow:
1. Sample `K` diverse latent codes `z ~ N(0, sigma^2 I)` (stratified for basin
   diversity) and decode conditional lens prescriptions `x_k = G_theta(z | spec)`.
2. Immediately apply fast physical constraint manifold projection
   (`project_to_feasible_manifold`) to repair thickness/edge bounds and snap
   EFL/TTL onto the valid ray-traceable manifold.
3. Screen candidates via fast value-only raytracing and refine the top-`m`
   candidates using Phase 2 `CodeVDLSOptimizer` or Track A `L2ODLSOptimizer`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    compute_paraxial,
    evaluate_constraints,
    evaluate_merit,
)
from src.optimizer.codev_dls_repro import (
    CodeVDLSOptimizer,
    DLSConfig,
    OptimizationResult,
    _compute_variable_scales,
    _constraint_l1_violation,
)


@dataclass
class TargetOpticalSpec:
    """High-level optical design specification conditioning the generative model."""

    efl_target: float
    f_number: float
    hfov_deg: float
    ttl_max: float
    bfl_min: float = 0.5
    constraint_spec: ConstraintSpec | None = None

    def to_condition_vector(self) -> np.ndarray:
        """4-D normalized conditioning vector."""
        return np.array(
            [
                np.log(max(self.efl_target, 1e-3)),
                np.log(max(self.f_number, 0.5)),
                float(self.hfov_deg) / 45.0,
                float(self.ttl_max) / max(self.efl_target, 1e-3),
            ],
            dtype=np.float64,
        )


@dataclass
class CandidateSummary:
    """Screening and refinement record for one proposed starting point."""

    index: int
    source: str
    screen_merit: float
    screen_rms_um: float
    screen_valid_ratio: float
    screen_eq_viol: float
    refined: bool = False
    final_merit: float | None = None
    final_rms_um: float | None = None
    max_eq_violation: float | None = None
    max_ineq_violation: float | None = None
    cycles: int = 0


@dataclass
class GenerativeProposalResult:
    """Output of generative proposal + physical projection + KKT-DLS refinement."""

    best_result: OptimizationResult
    candidates: list[CandidateSummary]
    valid_candidate_ratio: float
    elapsed_sec: float


def scale_lens_to_efl(lens: LensSystem, target_efl: float, target_f_number: float | None = None, target_hfov_deg: float | None = None) -> LensSystem:
    """Apply exact paraxial & geometric optical scaling law to hit `target_efl`.

    Under uniform spatial scaling `s = target_efl / current_efl`:
    - `curvature -> curvature / s`
    - `thickness -> thickness * s`
    - `semi_diameter -> semi_diameter * s`
    - `asphere A_m -> A_m / s^(m - 1)` (conic `k` is dimensionless)
    - `epd -> target_efl / target_f_number` (or `epd * s`)
    """
    scaled = lens.clone()
    parax = compute_paraxial(scaled, with_grad=False)
    cur_efl = float(parax.efl)
    if abs(cur_efl) < 1e-9:
        s = 1.0
    else:
        s = float(target_efl) / cur_efl
        if s <= 0.0:
            s = abs(s)

    for surf in scaled.surfaces:
        surf.curvature = surf.curvature / s
        surf.thickness = surf.thickness * s
        surf.semi_diameter = surf.semi_diameter * s
        if surf.asphere_coeffs:
            surf.asphere_coeffs = {
                order: coeff / (s ** (order - 1))
                for order, coeff in surf.asphere_coeffs.items()
            }

    if target_f_number is not None:
        scaled.epd = float(target_efl) / float(target_f_number)
    else:
        scaled.epd = scaled.epd * s

    if target_hfov_deg is not None and len(scaled.fields_deg) >= 2:
        max_f = max(scaled.fields_deg)
        if max_f > 1e-9:
            ratio = float(target_hfov_deg) / max_f
            scaled.fields_deg = [f * ratio for f in scaled.fields_deg]

    return scaled


def project_to_feasible_manifold(
    lens: LensSystem,
    spec: ConstraintSpec | None,
    max_iters: int = 5,
    svd_rcond: float = 1e-10,
) -> LensSystem:
    """Fast physical repair + SVD minimum-norm projection onto constraint manifold.

    1. Clamps positive center thicknesses / air gaps to physically safe minimums
       so rays can propagate without surface overlap or TIR collapse.
    2. Runs up to `max_iters` damped minimum-norm SVD steps `C dx = -c` over
       equality and violated inequality constraints.
    """
    cur = lens.clone()

    # Step 1: Hard physical clamp on center thicknesses before raytracing
    for i, surf in enumerate(cur.surfaces):
        is_last = i == len(cur.surfaces) - 1
        if surf.is_glass():
            min_ct = spec.ct_min_glass if (spec and spec.ct_min_glass is not None) else 0.15
            max_ct = spec.ct_max_glass if (spec and spec.ct_max_glass is not None) else 15.0
            surf.thickness = float(np.clip(surf.thickness, min_ct * 1.05, max_ct * 0.95))
        else:
            if is_last:
                min_bfl = spec.bfl_min if (spec and spec.bfl_min is not None) else 0.2
                surf.thickness = max(float(surf.thickness), min_bfl * 1.05)
            else:
                min_air = spec.ct_min_air if (spec and spec.ct_min_air is not None) else 0.05
                surf.thickness = max(float(surf.thickness), min_air * 1.05)

    if spec is None:
        return cur

    # Step 2: Iterative SVD minimum-norm manifold projection
    x = cur.get_variable_vector()
    for _ in range(max_iters):
        cons = evaluate_constraints(cur, spec, with_grad=True)
        viol = _constraint_l1_violation(cons)
        if viol < 1e-6:
            break

        act_idx = [
            i
            for i, (k, v) in enumerate(zip(cons.kinds, cons.values))
            if k == "eq" or v > 1e-6
        ]
        if not act_idx:
            break

        C_act = cons.jacobian[act_idx, :]
        c_act = cons.values[act_idx]
        # Scale columns using nominal physical scales so curvatures/thicknesses/aspheres balance
        meta = cur.variable_metadata()
        col_scales = np.asarray([max(m.nominal_scale, 1e-12) for m in meta], dtype=np.float64)
        C_s = C_act * col_scales[None, :]

        row_n = np.linalg.norm(C_s, axis=1)
        row_n = np.where(row_n > 1e-14, row_n, 1.0)
        U, s_vals, Vt = np.linalg.svd(C_s / row_n[:, None], full_matrices=False)
        if s_vals.size == 0 or s_vals[0] <= 1e-14:
            break
        r = int(np.sum(s_vals > svd_rcond * s_vals[0]))
        dx_s = Vt[:r, :].T @ ((U[:, :r].T @ (-(c_act / row_n))) / s_vals[:r])
        norm_s = float(np.linalg.norm(dx_s))
        if norm_s > 2.0:
            dx_s = dx_s * (2.0 / norm_s)
        dx = col_scales * dx_s

        # Backtracking line search to ensure L1 violation decreases and stays ray-valid
        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            cand = cur.with_variables(x + alpha * dx)
            # Keep thicknesses positive
            if any(s.thickness <= 1e-4 for s in cand.surfaces):
                continue
            c_try = evaluate_constraints(cand, spec, with_grad=False)
            if _constraint_l1_violation(c_try) < viol:
                cur = cand
                x = cur.get_variable_vector()
                accepted = True
                break
        if not accepted:
            break

    return cur


class ConditionalLensGenerator:
    """Conditional Variational Autoencoder (CVAE) for optical starting-point generation.

    Trained in pure `float64` NumPy with exact analytical ELBO backpropagation
    (reconstruction MSE + beta * KL divergence) over dimensionless lens designs
    conditioned on `[log(EFL), log(F/#), HFOV/45, TTL/EFL]`.
    """

    def __init__(
        self,
        template_lens: LensSystem,
        latent_dim: int = 6,
        hidden_dim: int = 24,
        seed: int = 42,
    ):
        self.template_lens = template_lens.clone()
        self.x_dim = len(template_lens.variable_metadata())
        self.cond_dim = 4
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        # Normalization statistics fitted on dimensionless training data
        self.x_mean = np.zeros(self.x_dim, dtype=np.float64)
        self.x_std = np.ones(self.x_dim, dtype=np.float64)
        self.c_mean = np.zeros(self.cond_dim, dtype=np.float64)
        self.c_std = np.ones(self.cond_dim, dtype=np.float64)
        self.is_trained = False
        self.train_losses: list[float] = []

        rng = np.random.default_rng(seed)
        enc_in = self.x_dim + self.cond_dim
        dec_in = self.latent_dim + self.cond_dim

        # Encoder: [x_norm || c_norm] -> h_enc (tanh) -> (mu_z, logvar_z)
        self.W_enc1 = rng.normal(0.0, np.sqrt(1.0 / enc_in) * 0.5, size=(enc_in, self.hidden_dim))
        self.b_enc1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W_mu = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim) * 0.3, size=(self.hidden_dim, self.latent_dim))
        self.b_mu = np.zeros(self.latent_dim, dtype=np.float64)
        self.W_lv = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim) * 0.1, size=(self.hidden_dim, self.latent_dim))
        self.b_lv = np.full(self.latent_dim, -0.5, dtype=np.float64)

        # Decoder: [z || c_norm] -> h_dec (tanh) -> x_norm_hat
        self.W_dec1 = rng.normal(0.0, np.sqrt(1.0 / dec_in) * 0.5, size=(dec_in, self.hidden_dim))
        self.b_dec1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W_dec2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim) * 0.3, size=(self.hidden_dim, self.x_dim))
        self.b_dec2 = np.zeros(self.x_dim, dtype=np.float64)

    def _lens_to_dimensionless(self, lens: LensSystem) -> tuple[np.ndarray, np.ndarray]:
        """Convert lens into EFL=1 dimensionless variable vector + condition vector."""
        parax = compute_paraxial(lens, with_grad=False)
        efl = max(abs(float(parax.efl)), 1e-3)
        f_num = max(abs(float(parax.f_number)), 0.5)
        hfov = max(lens.fields_deg) if lens.fields_deg else 20.0
        ttl = max(float(parax.ttl), 1e-3)
        cond = np.array([np.log(efl), np.log(f_num), hfov / 45.0, ttl / efl], dtype=np.float64)

        unit_lens = scale_lens_to_efl(lens, target_efl=1.0)
        return unit_lens.get_variable_vector(), cond

    def build_synthetic_design_library(
        self,
        n_samples: int = 36,
        efl_range: tuple[float, float] = (0.7, 1.4),
        fnum_range: tuple[float, float] = (0.85, 1.25),
        hfov_range: tuple[float, float] = (0.8, 1.15),
        constraint_spec_builder=None,
        seed: int = 101,
    ) -> list[LensSystem]:
        """Generate a physically valid conditional lens library from `template_lens`.

        Combines geometric optical scaling with physically valid structural
        bending/spacing variations and fast feasibility projection + brief KKT-DLS
        relaxation so the CVAE learns the true low-merit design manifold.
        """
        rng = np.random.default_rng(seed)
        base = self.template_lens.clone()
        base_parax = compute_paraxial(base, with_grad=False)
        base_efl = abs(float(base_parax.efl))
        base_fnum = abs(float(base_parax.f_number))
        base_hfov = max(base.fields_deg) if base.fields_deg else 20.0

        meta = base.variable_metadata()
        library: list[LensSystem] = [base.clone()]

        for i in range(n_samples - 1):
            efl_t = base_efl * float(rng.uniform(*efl_range))
            fnum_t = base_fnum * float(rng.uniform(*fnum_range))
            hfov_t = base_hfov * float(rng.uniform(*hfov_range))

            cand = scale_lens_to_efl(base, target_efl=efl_t, target_f_number=fnum_t, target_hfov_deg=hfov_t)
            x_c = cand.get_variable_vector()
            # Apply smooth physically realistic structural bending perturbations
            noise = np.zeros_like(x_c)
            for j, m in enumerate(meta):
                if m.kind == "curvature":
                    noise[j] = rng.normal(0.0, 0.045) * (abs(x_c[j]) + 0.05 * m.nominal_scale)
                elif m.kind == "thickness":
                    noise[j] = rng.normal(0.0, 0.05) * max(abs(x_c[j]), 0.1 * m.nominal_scale)
                elif m.kind.startswith("asphere_A"):
                    noise[j] = rng.normal(0.0, 0.08) * (abs(x_c[j]) + 0.01 * m.nominal_scale)
                else:
                    noise[j] = rng.normal(0.0, 0.04) * m.nominal_scale

            cand = cand.with_variables(x_c + noise)
            spec = constraint_spec_builder(efl_t, fnum_t, hfov_t) if constraint_spec_builder else ConstraintSpec(efl_target=efl_t)
            cand = project_to_feasible_manifold(cand, spec, max_iters=3)

            # Quick 3-cycle KKT-DLS relaxation on every 3rd sample to enrich low-merit manifold
            if i % 3 == 0:
                res = CodeVDLSOptimizer(
                    DLSConfig(max_cycles=3, lambda_init=5e-2, n_rings=2, n_arms=4)
                ).optimize(cand, spec)
                if res.final_merit < res.initial_merit and res.max_eq_violation < 1e-3:
                    cand = res.lens

            m_eval = evaluate_merit(cand, n_rings=2, n_arms=4, with_grad=False)
            if m_eval.valid_ray_ratio >= 0.99 and np.isfinite(m_eval.merit):
                library.append(cand)

        return library

    def fit(
        self,
        lenses: list[LensSystem],
        epochs: int = 160,
        lr: float = 1.5e-2,
        beta_kl: float = 0.05,
        seed: int = 7,
    ) -> list[float]:
        """Train the float64 CVAE via exact analytical ELBO backpropagation."""
        if len(lenses) < 2:
            raise ValueError("Need at least 2 lenses to train ConditionalLensGenerator.")

        X_list, C_list = [], []
        for lns in lenses:
            xv, cv = self._lens_to_dimensionless(lns)
            X_list.append(xv)
            C_list.append(cv)

        X_raw = np.vstack(X_list)
        C_raw = np.vstack(C_list)

        self.x_mean = np.mean(X_raw, axis=0)
        self.x_std = np.maximum(np.std(X_raw, axis=0), 1e-6)
        self.c_mean = np.mean(C_raw, axis=0)
        self.c_std = np.maximum(np.std(C_raw, axis=0), 1e-6)

        X = (X_raw - self.x_mean[None, :]) / self.x_std[None, :]
        C = (C_raw - self.c_mean[None, :]) / self.c_std[None, :]
        n_data = X.shape[0]

        param_names = [
            "W_enc1", "b_enc1", "W_mu", "b_mu", "W_lv", "b_lv",
            "W_dec1", "b_dec1", "W_dec2", "b_dec2",
        ]
        m_adam = {k: np.zeros_like(getattr(self, k)) for k in param_names}
        v_adam = {k: np.zeros_like(getattr(self, k)) for k in param_names}

        rng = np.random.default_rng(seed)
        losses: list[float] = []

        for epoch in range(1, epochs + 1):
            # Forward encoder
            enc_in = np.concatenate([X, C], axis=1)             # (B, x_dim + cond_dim)
            h_enc = np.tanh(enc_in @ self.W_enc1 + self.b_enc1) # (B, H)
            mu_z = h_enc @ self.W_mu + self.b_mu                # (B, Z)
            logvar_z = np.clip(h_enc @ self.W_lv + self.b_lv, -6.0, 2.0)
            std_z = np.exp(0.5 * logvar_z)

            # Reparameterization trick
            eps = rng.normal(0.0, 1.0, size=mu_z.shape)
            z = mu_z + std_z * eps

            # Forward decoder
            dec_in = np.concatenate([z, C], axis=1)             # (B, Z + cond_dim)
            h_dec = np.tanh(dec_in @ self.W_dec1 + self.b_dec1) # (B, H)
            x_hat = h_dec @ self.W_dec2 + self.b_dec2           # (B, x_dim)

            # Loss: mean reconstruction MSE + beta * mean KL
            diff = x_hat - X
            recon_loss = float(np.mean(diff * diff))
            kl_per_sample = -0.5 * np.sum(1.0 + logvar_z - mu_z * mu_z - np.exp(logvar_z), axis=1)
            kl_loss = float(np.mean(kl_per_sample))
            loss = recon_loss + beta_kl * kl_loss
            losses.append(loss)

            # Exact analytical backward pass
            inv_bx = 2.0 / float(n_data * self.x_dim)
            d_xhat = inv_bx * diff                              # (B, x_dim)

            g_W_dec2 = h_dec.T @ d_xhat
            g_b_dec2 = np.sum(d_xhat, axis=0)
            d_hdec = (d_xhat @ self.W_dec2.T) * (1.0 - h_dec * h_dec)
            g_W_dec1 = dec_in.T @ d_hdec
            g_b_dec1 = np.sum(d_hdec, axis=0)

            d_dec_in = d_hdec @ self.W_dec1.T
            d_z = d_dec_in[:, : self.latent_dim]                # (B, Z)

            # Gradients wrt mu_z and logvar_z from reconstruction + KL
            d_mu = d_z + (beta_kl / float(n_data)) * mu_z
            d_lv = d_z * (0.5 * std_z * eps) + (beta_kl / float(n_data)) * 0.5 * (np.exp(logvar_z) - 1.0)

            g_W_mu = h_enc.T @ d_mu
            g_b_mu = np.sum(d_mu, axis=0)
            g_W_lv = h_enc.T @ d_lv
            g_b_lv = np.sum(d_lv, axis=0)

            d_henc = (d_mu @ self.W_mu.T + d_lv @ self.W_lv.T) * (1.0 - h_enc * h_enc)
            g_W_enc1 = enc_in.T @ d_henc
            g_b_enc1 = np.sum(d_henc, axis=0)

            grads = {
                "W_enc1": g_W_enc1, "b_enc1": g_b_enc1,
                "W_mu": g_W_mu, "b_mu": g_b_mu,
                "W_lv": g_W_lv, "b_lv": g_b_lv,
                "W_dec1": g_W_dec1, "b_dec1": g_b_dec1,
                "W_dec2": g_W_dec2, "b_dec2": g_b_dec2,
            }

            b1, b2, eps_a = 0.9, 0.999, 1e-8
            for k in param_names:
                g = np.clip(grads[k], -5.0, 5.0)
                if k.startswith("W_"):
                    g = g + 1e-4 * getattr(self, k)
                m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * g
                v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (g * g)
                m_hat = m_adam[k] / (1.0 - b1 ** epoch)
                v_hat = v_adam[k] / (1.0 - b2 ** epoch)
                setattr(self, k, getattr(self, k) - lr * m_hat / (np.sqrt(v_hat) + eps_a))

        self.is_trained = True
        self.train_losses = losses
        return losses

    def decode(self, z: np.ndarray, target_spec: TargetOpticalSpec) -> LensSystem:
        """Decode latent code `z` conditioned on `target_spec` into a scaled LensSystem."""
        c_raw = target_spec.to_condition_vector()
        c_norm = (c_raw - self.c_mean) / self.c_std
        dec_in = np.concatenate([np.asarray(z, dtype=np.float64), c_norm], axis=0)
        h_dec = np.tanh(dec_in @ self.W_dec1 + self.b_dec1)
        x_norm = h_dec @ self.W_dec2 + self.b_dec2
        x_unit = x_norm * self.x_std + self.x_mean

        unit_template = scale_lens_to_efl(self.template_lens, target_efl=1.0)
        unit_lens = unit_template.with_variables(x_unit)
        # Scale dimensionless lens to exact target EFL, F/#, and HFOV
        scaled = scale_lens_to_efl(
            unit_lens,
            target_efl=target_spec.efl_target,
            target_f_number=target_spec.f_number,
            target_hfov_deg=target_spec.hfov_deg,
        )
        return scaled

    def sample_candidates(
        self,
        target_spec: TargetOpticalSpec,
        n_candidates: int = 10,
        latent_scale: float = 0.85,
        seed: int = 123,
    ) -> list[LensSystem]:
        """Generate `n_candidates` physically projected lenses matching `target_spec`."""
        rng = np.random.default_rng(seed)
        spec = target_spec.constraint_spec or ConstraintSpec(
            efl_target=target_spec.efl_target,
            ttl_max=target_spec.ttl_max,
            bfl_min=target_spec.bfl_min,
        )

        # Include z=0 (conditional mean) + stratified diverse latent samples
        z_codes = [np.zeros(self.latent_dim, dtype=np.float64)]
        for k in range(1, n_candidates):
            z_k = rng.normal(0.0, latent_scale, size=self.latent_dim)
            # Antithetic pairing for better coverage of design space
            if k % 2 == 0 and len(z_codes) >= 2:
                z_k = -0.8 * z_codes[-1] + 0.35 * z_k
            z_codes.append(z_k)

        lenses: list[LensSystem] = []
        for z in z_codes:
            raw_lens = self.decode(z, target_spec)
            proj_lens = project_to_feasible_manifold(raw_lens, spec, max_iters=4)
            lenses.append(proj_lens)
        return lenses

    def propose_and_refine(
        self,
        target_spec: TargetOpticalSpec,
        n_candidates: int = 10,
        top_k: int = 3,
        optimizer: Any | None = None,
        latent_scale: float = 0.85,
        seed: int = 123,
    ) -> GenerativeProposalResult:
        """End-to-end Track B pipeline: Generate -> Project -> Screen -> Refine."""
        t0 = time.perf_counter()
        spec = target_spec.constraint_spec or ConstraintSpec(
            efl_target=target_spec.efl_target,
            ttl_max=target_spec.ttl_max,
            bfl_min=target_spec.bfl_min,
        )
        opt = optimizer or CodeVDLSOptimizer(DLSConfig(max_cycles=20, lambda_init=5e-2, n_rings=2, n_arms=4))

        candidates = self.sample_candidates(
            target_spec=target_spec,
            n_candidates=n_candidates,
            latent_scale=latent_scale,
            seed=seed,
        )

        scored: list[tuple[float, int, LensSystem, CandidateSummary]] = []
        valid_count = 0
        for idx, cand in enumerate(candidates):
            m_eval = evaluate_merit(cand, n_rings=2, n_arms=4, with_grad=False)
            c_eval = evaluate_constraints(cand, spec, with_grad=False, trace=m_eval.trace)
            is_valid = m_eval.valid_ray_ratio >= 0.99 and np.isfinite(m_eval.merit)
            if is_valid:
                valid_count += 1
            rank_score = (
                m_eval.merit + 0.1 * _constraint_l1_violation(c_eval)
                if is_valid
                else 1e6 + (1.0 - m_eval.valid_ray_ratio) * 1e6
            )
            summary = CandidateSummary(
                index=idx,
                source="cvae_mean" if idx == 0 else f"cvae_z{idx}",
                screen_merit=float(m_eval.merit) if np.isfinite(m_eval.merit) else float("inf"),
                screen_rms_um=float(m_eval.mean_rms_spot_um),
                screen_valid_ratio=float(m_eval.valid_ray_ratio),
                screen_eq_viol=float(c_eval.max_eq_violation),
            )
            scored.append((rank_score, idx, cand, summary))

        scored.sort(key=lambda item: item[0])

        best_res: OptimizationResult | None = None
        best_obj = float("inf")
        for _, _, cand, summary in scored[: max(1, min(top_k, len(scored)))]:
            res = opt.optimize(cand, spec)
            summary.refined = True
            summary.final_merit = res.final_merit
            summary.final_rms_um = res.final_rms_spot_um
            summary.max_eq_violation = res.max_eq_violation
            summary.max_ineq_violation = res.max_ineq_violation
            summary.cycles = res.cycles

            # Prefer feasible lowest-merit solution
            feas_pen = 0.0 if (res.max_eq_violation <= 1e-4 and res.max_ineq_violation <= 1e-4) else 10.0
            obj = res.final_merit + feas_pen
            if obj < best_obj:
                best_obj = obj
                best_res = res

        assert best_res is not None
        return GenerativeProposalResult(
            best_result=best_res,
            candidates=[item[3] for item in scored],
            valid_candidate_ratio=float(valid_count) / float(max(len(candidates), 1)),
            elapsed_sec=time.perf_counter() - t0,
        )


def random_init_and_refine(
    template_lens: LensSystem,
    target_spec: TargetOpticalSpec,
    n_candidates: int = 10,
    top_k: int = 3,
    optimizer: Any | None = None,
    perturb_scale: float = 0.25,
    seed: int = 999,
) -> GenerativeProposalResult:
    """Baseline random initialization + KKT-DLS refinement for Track B comparison."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    spec = target_spec.constraint_spec or ConstraintSpec(
        efl_target=target_spec.efl_target,
        ttl_max=target_spec.ttl_max,
        bfl_min=target_spec.bfl_min,
    )
    opt = optimizer or CodeVDLSOptimizer(DLSConfig(max_cycles=20, lambda_init=5e-2, n_rings=2, n_arms=4))

    base_scaled = scale_lens_to_efl(
        template_lens,
        target_efl=target_spec.efl_target,
        target_f_number=target_spec.f_number,
        target_hfov_deg=target_spec.hfov_deg,
    )
    x0 = base_scaled.get_variable_vector()
    meta = base_scaled.variable_metadata()

    scored: list[tuple[float, int, LensSystem, CandidateSummary]] = []
    valid_count = 0
    for idx in range(n_candidates):
        noise = np.array(
            [rng.normal(0.0, perturb_scale) * (abs(x0[j]) + 0.1 * meta[j].nominal_scale) for j in range(len(x0))],
            dtype=np.float64,
        )
        cand = base_scaled.with_variables(x0 + noise)
        # Minimal positive-thickness guard only (blind random init without generative manifold prior)
        for s in cand.surfaces:
            if s.thickness < 0.05:
                s.thickness = 0.05

        m_eval = evaluate_merit(cand, n_rings=2, n_arms=4, with_grad=False)
        c_eval = evaluate_constraints(cand, spec, with_grad=False, trace=m_eval.trace)
        is_valid = m_eval.valid_ray_ratio >= 0.99 and np.isfinite(m_eval.merit)
        if is_valid:
            valid_count += 1
        rank_score = (
            m_eval.merit + 0.1 * _constraint_l1_violation(c_eval)
            if is_valid
            else 1e6 + (1.0 - m_eval.valid_ray_ratio) * 1e6
        )
        summary = CandidateSummary(
            index=idx,
            source=f"rand_{idx}",
            screen_merit=float(m_eval.merit) if np.isfinite(m_eval.merit) else float("inf"),
            screen_rms_um=float(m_eval.mean_rms_spot_um),
            screen_valid_ratio=float(m_eval.valid_ray_ratio),
            screen_eq_viol=float(c_eval.max_eq_violation),
        )
        scored.append((rank_score, idx, cand, summary))

    scored.sort(key=lambda item: item[0])

    best_res: OptimizationResult | None = None
    best_obj = float("inf")
    for _, _, cand, summary in scored[: max(1, min(top_k, len(scored)))]:
        res = opt.optimize(cand, spec)
        summary.refined = True
        summary.final_merit = res.final_merit
        summary.final_rms_um = res.final_rms_spot_um
        summary.max_eq_violation = res.max_eq_violation
        summary.max_ineq_violation = res.max_ineq_violation
        summary.cycles = res.cycles

        feas_pen = 0.0 if (res.max_eq_violation <= 1e-4 and res.max_ineq_violation <= 1e-4) else 10.0
        obj = res.final_merit + feas_pen
        if obj < best_obj:
            best_obj = obj
            best_res = res

    assert best_res is not None
    return GenerativeProposalResult(
        best_result=best_res,
        candidates=[item[3] for item in scored],
        valid_candidate_ratio=float(valid_count) / float(max(len(scored), 1)),
        elapsed_sec=time.perf_counter() - t0,
    )
