"""Track C: Differentiable FFT PSF/MTF Engine & Multiphysics Neural Surrogate (float64).

Provides two core capabilities specified in PRD v1.1.0 (FR-4.3):

1. `DifferentiableFFTMTF`:
   - Traces a regular 2D circular exit-pupil grid using Phase 1's exact
     `float64` Forward-Mode AD `opd_waves`.
   - Constructs the complex generalized pupil function
     `P(rho_x, rho_y) = A(rho_x, rho_y) * exp(i * 2*pi * OPD_tilt_removed)`
     zero-padded by `pad_factor=2` for Nyquist-sampled PSF/OTF.
   - Computes incoherent PSF, Strehl ratio, and Tangential/Sagittal MTF curves
     calibrated to the exact diffraction cutoff `nu_c = 1 / (lambda * F/#)`.
   - Computes exact analytical gradients `d(L_MTF)/dx` via Reverse-Mode FFT
     adjoint backpropagation chained with Phase 1's `d(OPD)/dx` (verified
     against finite differences to < 1e-6).

2. `MultiphysicsSurrogate`:
   - Pure `float64` Multi-Scale Gaussian RBF + Linear Residual surrogate model
     for integrating expensive RSoft (diffractive/nano-optics efficiency) and
     LightTools (stray-light / ghost irradiance / thermal shift) simulations
     directly into differentiable optical optimization with exact analytical
     gradients `d(y_hat)/dx`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from src.raytracer import (
    DualArray,
    LensSystem,
    compute_paraxial,
    trace_system,
)
from src.raytracer.autodiff import raw_val


@dataclass
class FieldMTFResult:
    """Polychromatic PSF / MTF metrics for a single field angle."""

    field_deg: float
    frequencies_lpmm: np.ndarray     # shape (K,)
    mtf_tangential: np.ndarray       # shape (K,)
    mtf_sagittal: np.ndarray         # shape (K,)
    mtf_diff_limit: np.ndarray       # analytical diffraction-limited MTF at same freqs
    strehl_ratio: float
    rms_wfe_waves: float             # piston+tilt removed polychromatic RMS wavefront error
    psf_2d: np.ndarray               # centered 2D normalized polychromatic PSF


@dataclass
class FFTMTFEvaluation:
    """Complete polychromatic FFT PSF/MTF evaluation with optional exact gradient."""

    fields: list[FieldMTFResult]
    target_freq_lpmm: float
    mean_mtf_at_target: float
    mtf_loss: float                  # scalar differentiable loss: mean((1 - MTF_T/S(target))^2)
    gradient: np.ndarray | None      # exact analytical d(mtf_loss)/dx of shape (N,)
    cutoff_freq_lpmm: float          # primary wavelength diffraction cutoff 1/(lambda*F/#)


def analytical_diffraction_mtf(freq_lpmm: np.ndarray, cutoff_lpmm: float) -> np.ndarray:
    """Exact incoherent circular-aperture diffraction-limited MTF formula."""
    rho = np.clip(np.asarray(freq_lpmm, dtype=np.float64) / max(float(cutoff_lpmm), 1e-12), 0.0, 1.0)
    return (2.0 / np.pi) * (np.arccos(rho) - rho * np.sqrt(np.maximum(1.0 - rho * rho, 0.0)))


class DifferentiableFFTMTF:
    """Exact float64 Differentiable FFT PSF / OTF / MTF Engine."""

    def __init__(
        self,
        grid_size: int = 32,
        pad_factor: int = 2,
        remove_tilt: bool = True,
    ):
        if grid_size < 8 or grid_size % 2 != 0:
            raise ValueError("grid_size must be an even integer >= 8.")
        self.grid_size = int(grid_size)
        self.pad_factor = int(pad_factor)
        self.n_pad = self.grid_size * self.pad_factor
        self.remove_tilt = bool(remove_tilt)

        # Build regular circular pupil coordinates in [-1, 1]^2
        # Pixel center spacing = 2 / grid_size so pupil diameter = grid_size pixels exactly.
        lin = np.linspace(-1.0 + 1.0 / self.grid_size, 1.0 - 1.0 / self.grid_size, self.grid_size)
        px_grid, py_grid = np.meshgrid(lin, lin)
        mask = (px_grid * px_grid + py_grid * py_grid) <= 1.0

        self._mask_2d = mask
        self._iy, self._ix = np.nonzero(mask)
        self._px_in = px_grid[mask]
        self._py_in = py_grid[mask]
        self._n_ap = int(self._px_in.size)

        # Prepend chief ray (0, 0) at index 0 as required by `trace_system`
        self._pupil_xy = np.vstack(
            [
                np.array([[0.0, 0.0]], dtype=np.float64),
                np.column_stack([self._px_in, self._py_in]),
            ]
        )

        # Exact linear piston+tilt removal operator Q = I - B (B^T B)^{-1} B^T
        B = np.column_stack([np.ones(self._n_ap, dtype=np.float64), self._px_in, self._py_in])
        BtB_inv = np.linalg.inv(B.T @ B)
        self._tilt_proj = np.eye(self._n_ap, dtype=np.float64) - B @ BtB_inv @ B.T

        # Precompute diffraction-limited peak PSF (W = 0) for exact Strehl ratio
        P0 = np.zeros((self.n_pad, self.n_pad), dtype=np.complex128)
        P0[self._iy, self._ix] = 1.0
        E0 = np.fft.fft2(P0)
        I0 = np.abs(E0) ** 2
        self._ideal_psf_peak = float(np.max(I0) / np.sum(I0))

    def _single_wavefront_psf_otf(
        self,
        opd_ap: np.ndarray,
        valid_ap: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Forward FFT from aperture OPD (waves) -> PSF, OTF, and cache for adjoint."""
        w_raw = np.where(valid_ap, opd_ap, 0.0)
        w = (self._tilt_proj @ w_raw) if self.remove_tilt else w_raw

        P = np.zeros((self.n_pad, self.n_pad), dtype=np.complex128)
        amp = valid_ap.astype(np.float64)
        P[self._iy, self._ix] = amp * np.exp(1j * 2.0 * np.pi * w)

        E = np.fft.fft2(P)
        I_raw = (E.real * E.real) + (E.imag * E.imag)
        S = max(float(np.sum(I_raw)), 1e-30)
        I_hat = I_raw / S
        OTF = np.fft.fft2(I_hat)
        return w, P, E, I_hat, OTF, S

    def _adjoint_otf_to_opd(
        self,
        dL_dOTF: np.ndarray,
        P: np.ndarray,
        E: np.ndarray,
        I_hat: np.ndarray,
        S: float,
        valid_ap: np.ndarray,
    ) -> np.ndarray:
        """Exact reverse-mode adjoint from complex OTF gradient -> dL/d(opd_raw)."""
        n2 = float(self.n_pad * self.n_pad)
        # OTF = fft2(I_hat) -> dL/dI_hat = Re(N^2 * ifft2(dL_dOTF))
        dL_dIhat = np.real(n2 * np.fft.ifft2(dL_dOTF))
        # I_hat = I / S -> dL/dI = (dL_dIhat - sum(dL_dIhat * I_hat)) / S
        dot_term = float(np.sum(dL_dIhat * I_hat))
        dL_dI = (dL_dIhat - dot_term) / S
        # I = |E|^2 -> dL/dE = 2 * dL_dI * E
        dL_dE = 2.0 * dL_dI * E
        # E = fft2(P) -> dL/dP = N^2 * ifft2(dL_dE)
        dL_dP = n2 * np.fft.ifft2(dL_dE)
        # P = A * exp(i * 2*pi * w) -> dL/dw = 2*pi * Im(dL_dP * conj(P))
        dL_dw_grid = 2.0 * np.pi * np.imag(dL_dP * np.conj(P))
        dL_dw = dL_dw_grid[self._iy, self._ix]
        if self.remove_tilt:
            dL_dw_raw = self._tilt_proj.T @ dL_dw
        else:
            dL_dw_raw = dL_dw
        return np.where(valid_ap, dL_dw_raw, 0.0)

    def evaluate(
        self,
        lens: LensSystem,
        target_freq_lpmm: float = 50.0,
        with_grad: bool = True,
    ) -> FFTMTFEvaluation:
        """Compute polychromatic PSF/MTF across all fields and optional exact gradient."""
        trace = trace_system(lens, pupil_xy=self._pupil_xy, with_grad=with_grad)
        parax = trace.paraxial
        f_num = abs(float(raw_val(parax.f_number)))
        n_fields = len(lens.fields_deg)
        n_wl = len(lens.wavelengths_nm)
        n_vars = len(lens.variable_metadata())

        ww = np.asarray(lens.wavelength_weights, dtype=np.float64)
        ww = ww / np.sum(ww)
        fw = np.asarray(lens.field_weights, dtype=np.float64)
        fw = fw / np.sum(fw)

        # Primary wavelength sets common spatial frequency sampling axis [0 .. nu_c_primary]
        wl0_mm = float(lens.wavelengths_nm[0]) * 1e-6
        cutoff_primary = 1.0 / max(wl0_mm * f_num, 1e-12)
        n_freq = self.grid_size
        freqs_primary = (np.arange(n_freq, dtype=np.float64) / float(self.grid_size)) * cutoff_primary
        mtf_dl_primary = analytical_diffraction_mtf(freqs_primary, cutoff_primary)

        opd_val = raw_val(trace.opd_waves)
        opd_jac = trace.opd_waves.jac if isinstance(trace.opd_waves, DualArray) else None
        fnum_jac = (
            np.sign(float(raw_val(parax.f_number))) * parax.f_number.jac
            if isinstance(parax.f_number, DualArray)
            else None
        )

        grad_total = np.zeros(n_vars, dtype=np.float64) if (with_grad and n_vars > 0) else None
        field_results: list[FieldMTFResult] = []
        mtf_target_vals: list[float] = []
        loss_total = 0.0
        eps_mtf = 1e-12

        for f_idx in range(n_fields):
            # Polychromatic weighted OTF & PSF (interpolated onto primary frequency bins)
            poly_mtf_t = np.zeros(n_freq, dtype=np.float64)
            poly_mtf_s = np.zeros(n_freq, dtype=np.float64)
            poly_psf = np.zeros((self.n_pad, self.n_pad), dtype=np.float64)
            rms_wfe_acc = 0.0

            # Store per-wavelength caches for exact reverse-mode gradient
            wl_caches = []
            poly_otf_t_target = 0.0 + 0.0j
            poly_otf_s_target = 0.0 + 0.0j

            for w_idx in range(n_wl):
                wl_mm = float(lens.wavelengths_nm[w_idx]) * 1e-6
                cutoff_w = 1.0 / max(wl_mm * f_num, 1e-12)
                freqs_w = (np.arange(n_freq, dtype=np.float64) / float(self.grid_size)) * cutoff_w

                opd_ap = opd_val[f_idx, w_idx, 1:]
                valid_ap = trace.valid_mask[f_idx, w_idx, 1:]
                w_clean, P, E, I_hat, OTF, S = self._single_wavefront_psf_otf(opd_ap, valid_ap)

                rms_wfe_acc += ww[w_idx] * float(np.sqrt(np.mean(w_clean * w_clean)))
                poly_psf += ww[w_idx] * np.fft.fftshift(I_hat)

                # Tangential = Y-axis (col 0), Sagittal = X-axis (row 0)
                otf_t = OTF[:n_freq, 0]
                otf_s = OTF[0, :n_freq]
                mtf_t_w = np.sqrt(otf_t.real ** 2 + otf_t.imag ** 2 + eps_mtf ** 2)
                mtf_s_w = np.sqrt(otf_s.real ** 2 + otf_s.imag ** 2 + eps_mtf ** 2)

                poly_mtf_t += ww[w_idx] * np.interp(freqs_primary, freqs_w, mtf_t_w, right=0.0)
                poly_mtf_s += ww[w_idx] * np.interp(freqs_primary, freqs_w, mtf_s_w, right=0.0)

                # Exact linear interpolation weights on discrete OTF grid at target_freq_lpmm
                k_raw = float(target_freq_lpmm) * wl_mm * f_num * float(self.grid_size)
                k_clamped = float(np.clip(k_raw, 0.0, float(n_freq - 2)))
                k0 = int(np.floor(k_clamped))
                frac = k_clamped - float(k0)
                k1 = k0 + 1
                in_bounds = (0.0 < k_raw) and (k_raw < float(n_freq - 2))

                otf_t_at = (1.0 - frac) * OTF[k0, 0] + frac * OTF[k1, 0]
                otf_s_at = (1.0 - frac) * OTF[0, k0] + frac * OTF[0, k1]
                poly_otf_t_target += ww[w_idx] * otf_t_at
                poly_otf_s_target += ww[w_idx] * otf_s_at

                wl_caches.append((w_idx, wl_mm, k0, k1, frac, in_bounds, P, E, I_hat, OTF, S, valid_ap))

            mtf_t_tgt = float(np.sqrt(poly_otf_t_target.real ** 2 + poly_otf_t_target.imag ** 2 + eps_mtf ** 2))
            mtf_s_tgt = float(np.sqrt(poly_otf_s_target.real ** 2 + poly_otf_s_target.imag ** 2 + eps_mtf ** 2))
            mtf_target_vals.append(0.5 * (mtf_t_tgt + mtf_s_tgt))

            # Differentiable target loss: weighted 0.5 * ((1 - MTF_T)^2 + (1 - MTF_S)^2)
            field_loss = 0.5 * ((1.0 - mtf_t_tgt) ** 2 + (1.0 - mtf_s_tgt) ** 2)
            loss_total += fw[f_idx] * field_loss

            if grad_total is not None and opd_jac is not None:
                dL_dmtf_t = fw[f_idx] * (mtf_t_tgt - 1.0)
                dL_dmtf_s = fw[f_idx] * (mtf_s_tgt - 1.0)
                dL_dpoly_t = dL_dmtf_t * (poly_otf_t_target / mtf_t_tgt)
                dL_dpoly_s = dL_dmtf_s * (poly_otf_s_target / mtf_s_tgt)

                for w_idx, wl_mm, k0, k1, frac, in_bounds, P, E, I_hat, OTF, S, valid_ap in wl_caches:
                    dL_dOTF = np.zeros((self.n_pad, self.n_pad), dtype=np.complex128)
                    dL_dOTF[k0, 0] += ww[w_idx] * (1.0 - frac) * dL_dpoly_t
                    dL_dOTF[k1, 0] += ww[w_idx] * frac * dL_dpoly_t
                    dL_dOTF[0, k0] += ww[w_idx] * (1.0 - frac) * dL_dpoly_s
                    dL_dOTF[0, k1] += ww[w_idx] * frac * dL_dpoly_s

                    dL_dopd = self._adjoint_otf_to_opd(dL_dOTF, P, E, I_hat, S, valid_ap)
                    # Chain rule with exact Phase 1 Forward-Mode AD Jacobian d(OPD)/dx
                    J_opd = opd_jac[f_idx, w_idx, 1:, :]  # (n_ap, n_vars)
                    grad_total += dL_dopd @ J_opd

                    # Exact frequency-bin scaling derivative dL/d(frac) * d(k_raw)/d(F/#) * d(F/#)/dx
                    if in_bounds and fnum_jac is not None:
                        dL_dfrac = float(
                            np.real(np.conj(dL_dpoly_t) * ww[w_idx] * (OTF[k1, 0] - OTF[k0, 0]))
                            + np.real(np.conj(dL_dpoly_s) * ww[w_idx] * (OTF[0, k1] - OTF[0, k0]))
                        )
                        dk_dfnum = float(target_freq_lpmm) * wl_mm * float(self.grid_size)
                        grad_total += (dL_dfrac * dk_dfnum) * fnum_jac

            strehl = float(np.max(poly_psf) / max(self._ideal_psf_peak, 1e-30))
            field_results.append(
                FieldMTFResult(
                    field_deg=float(lens.fields_deg[f_idx]),
                    frequencies_lpmm=freqs_primary,
                    mtf_tangential=poly_mtf_t,
                    mtf_sagittal=poly_mtf_s,
                    mtf_diff_limit=mtf_dl_primary,
                    strehl_ratio=float(np.clip(strehl, 0.0, 1.0)),
                    rms_wfe_waves=rms_wfe_acc,
                    psf_2d=poly_psf,
                )
            )

        return FFTMTFEvaluation(
            fields=field_results,
            target_freq_lpmm=float(target_freq_lpmm),
            mean_mtf_at_target=float(np.mean(mtf_target_vals)),
            mtf_loss=float(loss_total),
            gradient=grad_total,
            cutoff_freq_lpmm=cutoff_primary,
        )


@dataclass
class MultiphysicsPrediction:
    """Predicted RSoft / LightTools multiphysics metrics and exact analytical Jacobian."""

    values: np.ndarray               # shape (M_out,)
    jacobian: np.ndarray             # shape (M_out, N_vars)
    metric_names: list[str]


class MultiphysicsSurrogate:
    """Differentiable Multi-Scale RBF + Linear Surrogate for RSoft / LightTools (float64).

    Designed for low-to-medium simulation budgets (20–500 expensive wave-optics
    or stray-light simulations). Provides exact analytical Jacobian `dy_hat/dx`
    so multiphysics objectives (e.g., Ghost/Stray-Light irradiance, RSoft
    diffraction efficiency, thermal focus drift) can be jointly optimized with
    CODE V-style ray aberration & FFT MTF losses.
    """

    def __init__(
        self,
        metric_names: list[str] | None = None,
        length_scale: float = 2.0,
        ridge_reg: float = 1e-4,
    ):
        self.metric_names = list(metric_names or ["ghost_stray_index", "rsoft_diff_efficiency"])
        self.length_scale = float(length_scale)
        self.ridge_reg = float(ridge_reg)

        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.centers: np.ndarray | None = None    # (K, N) standardized
        self.w_rbf: np.ndarray | None = None      # (K, M_out)
        self.w_lin: np.ndarray | None = None      # (N, M_out)
        self.bias: np.ndarray | None = None       # (M_out,)
        self.is_fitted = False

    def fit(self, X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
        """Fit surrogate on `(X, Y)` simulation dataset in `float64`."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        n_samples, n_dim = X.shape
        n_out = Y.shape[1]
        if len(self.metric_names) != n_out:
            self.metric_names = [f"metric_{i}" for i in range(n_out)]

        self.x_mean = np.mean(X, axis=0)
        self.x_std = np.maximum(np.std(X, axis=0), 1e-8)
        self.y_mean = np.mean(Y, axis=0)
        self.y_std = np.maximum(np.std(Y, axis=0), 1e-8)

        Xn = (X - self.x_mean[None, :]) / self.x_std[None, :]
        Yn = (Y - self.y_mean[None, :]) / self.y_std[None, :]
        self.centers = Xn.copy()

        # Pairwise squared distances in standardized feature space
        sq_dists = np.sum((Xn[:, None, :] - Xn[None, :, :]) ** 2, axis=2)
        gamma = 1.0 / (2.0 * (self.length_scale ** 2) * max(float(n_dim), 1.0))
        K_mat = np.exp(-gamma * sq_dists)
        self._gamma = gamma

        # Solve joint ridge system: [K_mat | Xn | 1] @ [w_rbf; w_lin; bias] = Yn
        Phi = np.hstack([K_mat, Xn, np.ones((n_samples, 1), dtype=np.float64)])
        n_params = Phi.shape[1]
        reg = np.full(n_params, self.ridge_reg, dtype=np.float64)
        reg[-1] = 1e-10  # do not penalize intercept
        A = Phi.T @ Phi + np.diag(reg)
        theta = np.linalg.solve(A, Phi.T @ Yn)

        self.w_rbf = theta[:n_samples, :]
        self.w_lin = theta[n_samples : n_samples + n_dim, :]
        self.bias = theta[-1, :]
        self.is_fitted = True

        # Training RMSE in original units
        Y_pred = self.predict_batch(X)
        rmse = np.sqrt(np.mean((Y_pred - Y) ** 2, axis=0))
        return {name: float(val) for name, val in zip(self.metric_names, rmse)}

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted and self.centers is not None
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self.x_mean[None, :]) / self.x_std[None, :]
        sq_dists = np.sum((Xn[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        K_mat = np.exp(-self._gamma * sq_dists)
        Yn = K_mat @ self.w_rbf + Xn @ self.w_lin + self.bias[None, :]
        return Yn * self.y_std[None, :] + self.y_mean[None, :]

    def predict_with_grad(self, x: np.ndarray) -> MultiphysicsPrediction:
        """Evaluate surrogate prediction and exact analytical Jacobian dy/dx."""
        assert self.is_fitted and self.centers is not None
        x = np.asarray(x, dtype=np.float64)
        xn = (x - self.x_mean) / self.x_std

        diff = xn[None, :] - self.centers            # (K, N)
        sq_dists = np.sum(diff * diff, axis=1)       # (K,)
        k_vec = np.exp(-self._gamma * sq_dists)      # (K,)

        yn = k_vec @ self.w_rbf + xn @ self.w_lin + self.bias  # (M_out,)
        y_val = yn * self.y_std + self.y_mean

        # Analytical derivative d(yn)/d(xn):
        # d(k_i)/d(xn) = -2 * gamma * k_i * (xn - c_i)
        dk_dxn = (-2.0 * self._gamma) * (k_vec[:, None] * diff)  # (K, N)
        dyn_dxn = self.w_rbf.T @ dk_dxn + self.w_lin.T           # (M_out, N)

        # Chain rule through standardization: dy/dx = diag(y_std) @ dyn_dxn @ diag(1/x_std)
        jac = (self.y_std[:, None] * dyn_dxn) / self.x_std[None, :]
        return MultiphysicsPrediction(
            values=y_val,
            jacobian=jac,
            metric_names=list(self.metric_names),
        )


def generate_synthetic_multiphysics_dataset(
    base_lens: LensSystem,
    n_samples: int = 40,
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physics-inspired synthetic LightTools/RSoft dataset for cross-platform tests.

    Outputs two smooth physical metrics per prescription `x`:
    - `ghost_stray_index` (lower is better): increases with steep surface
      curvatures (higher Fresnel retro-reflection risk) and narrow air gaps.
    - `rsoft_diff_efficiency` (higher is better, in [0, 1]): high diffraction
      efficiency at moderate incidence/CRA, dropping with extreme steepness.
    """
    rng = np.random.default_rng(seed)
    x0 = base_lens.get_variable_vector()
    meta = base_lens.variable_metadata()
    n_vars = len(x0)

    X = np.zeros((n_samples, n_vars), dtype=np.float64)
    Y = np.zeros((n_samples, 2), dtype=np.float64)

    curv_idx = [m.index for m in meta if m.kind == "curvature"]
    thick_idx = [m.index for m in meta if m.kind == "thickness"]

    for i in range(n_samples):
        if i == 0:
            x = x0.copy()
        else:
            step = np.array(
                [rng.normal(0.0, 0.08) * (abs(x0[j]) + 0.05 * meta[j].nominal_scale) for j in range(n_vars)],
                dtype=np.float64,
            )
            x = x0 + step
        X[i] = x

        c_norm = float(np.mean(x[curv_idx] ** 2)) if curv_idx else 0.0
        t_inv = float(np.mean(1.0 / (np.abs(x[thick_idx]) + 0.2))) if thick_idx else 0.0
        # Smooth ghost irradiance risk & RSoft nano-grating efficiency proxies
        ghost_idx = 0.08 + 0.35 * np.tanh(c_norm * 10.0) + 0.05 * t_inv
        diff_eff = 0.96 - 0.18 * np.tanh(c_norm * 6.0) - 0.02 * np.sin(np.sum(x[: min(4, n_vars)])) ** 2
        Y[i, 0] = ghost_idx
        Y[i, 1] = np.clip(diff_eff, 0.1, 0.99)

    return X, Y
