"""End-to-End Hybrid AI Optical Optimization Pipeline (Track A + B + C).

Combines all three Phase 4 tracks into a unified workflow:
1. **Track B (`ConditionalLensGenerator`)**: Generates diverse conditional
   starting points matching `TargetOpticalSpec` and projects them onto the
   feasible physical constraint manifold.
2. **Track A (`L2ODLSOptimizer`)**: Rapidly converges top candidates under
   exact KKT constraints using L2O neural anisotropic damping + low-rank
   curvature preconditioning.
3. **Track C (`DifferentiableFFTMTF` + `MultiphysicsSurrogate`)**: Evaluates
   polychromatic diffraction PSF/MTF and RSoft/LightTools multiphysics proxies,
   followed by an optional constrained MTF + multiphysics gradient polish in
   the constraint nullspace.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    LensSystem,
    evaluate_constraints,
    evaluate_merit,
)
from src.optimizer.codev_dls_repro import (
    OptimizationResult,
    _compute_variable_scales,
    _constraint_l1_violation,
)
from .l2o_damping_net import L2ODLSConfig, L2ODLSOptimizer, L2ODampingNetwork
from .starting_point_gen import (
    ConditionalLensGenerator,
    GenerativeProposalResult,
    TargetOpticalSpec,
)
from .surrogate_mtf import (
    DifferentiableFFTMTF,
    FFTMTFEvaluation,
    MultiphysicsPrediction,
    MultiphysicsSurrogate,
)


@dataclass
class HybridPipelineConfig:
    """Configuration for End-to-End Track A + B + C Hybrid Optical Pipeline."""

    n_candidates: int = 8
    top_k_refine: int = 2
    l2o_config: L2ODLSConfig | None = None
    mtf_grid_size: int = 24
    mtf_target_freq_lpmm: float = 50.0
    mtf_polish_steps: int = 4
    mtf_weight: float = 1.0
    multiphysics_weight: float = 0.05
    latent_scale: float = 0.8
    seed: int = 42


@dataclass
class HybridOptimizationReport:
    """Full end-to-end report from Track A + B + C hybrid optimization."""

    best_lens: LensSystem
    seq_export: str
    proposal_result: GenerativeProposalResult
    mtf_before_polish: FFTMTFEvaluation
    mtf_after_polish: FFTMTFEvaluation
    multiphysics_before: MultiphysicsPrediction | None
    multiphysics_after: MultiphysicsPrediction | None
    final_rms_spot_um: float
    final_merit: float
    max_eq_violation: float
    max_ineq_violation: float
    elapsed_sec: float


def constrained_mtf_multiphysics_polish(
    lens: LensSystem,
    constraint_spec: ConstraintSpec | None,
    mtf_engine: DifferentiableFFTMTF,
    target_freq_lpmm: float = 50.0,
    multiphysics_surrogate: MultiphysicsSurrogate | None = None,
    n_steps: int = 5,
    mtf_weight: float = 1.0,
    multiphysics_weight: float = 0.05,
    tra_anchor_weight: float = 0.5,
) -> tuple[LensSystem, FFTMTFEvaluation, MultiphysicsPrediction | None]:
    """Nullspace-projected gradient polish balancing FFT MTF, Multiphysics, and TRA.

    Projects the composite gradient onto the SVD nullspace of active physical
    constraints so EFL/TTL/CT/ET constraints stay satisfied while lifting
    polychromatic MTF and reducing ghost/stray-light risk.
    """
    cur_lens = lens.clone()
    x = cur_lens.get_variable_vector()

    def _eval_composite(lns: LensSystem, with_grad: bool):
        mtf_ev = mtf_engine.evaluate(lns, target_freq_lpmm=target_freq_lpmm, with_grad=with_grad)
        merit_ev = evaluate_merit(lns, n_rings=2, n_arms=4, with_grad=with_grad)
        cons_ev = (
            evaluate_constraints(lns, constraint_spec, with_grad=with_grad, trace=merit_ev.trace)
            if constraint_spec is not None
            else None
        )
        mp_ev = (
            multiphysics_surrogate.predict_with_grad(lns.get_variable_vector())
            if (multiphysics_surrogate is not None and multiphysics_surrogate.is_fitted)
            else None
        )

        # Scalar composite objective:
        #   mtf_weight * L_MTF + tra_anchor_weight * Phi_TRA + mp_weight * (ghost - diff_eff)
        obj = mtf_weight * mtf_ev.mtf_loss + tra_anchor_weight * merit_ev.merit
        if mp_ev is not None:
            # Minimize metric 0 (ghost_stray_index), maximize metric 1 (rsoft_diff_efficiency) if present
            mp_obj = float(mp_ev.values[0]) - (float(mp_ev.values[1]) if len(mp_ev.values) > 1 else 0.0)
            obj += multiphysics_weight * mp_obj

        grad = None
        if with_grad:
            grad = np.zeros_like(x)
            if mtf_ev.gradient is not None:
                grad += mtf_weight * mtf_ev.gradient
            if merit_ev.gradient is not None:
                grad += tra_anchor_weight * merit_ev.gradient
            if mp_ev is not None:
                g_mp = mp_ev.jacobian[0] - (mp_ev.jacobian[1] if mp_ev.jacobian.shape[0] > 1 else 0.0)
                grad += multiphysics_weight * g_mp
        return obj, grad, mtf_ev, merit_ev, cons_ev, mp_ev

    obj, grad, mtf_ev, merit_ev, cons_ev, mp_ev = _eval_composite(cur_lens, with_grad=True)
    base_viol = _constraint_l1_violation(cons_ev) if cons_ev is not None else 0.0

    for _ in range(n_steps):
        if grad is None or not np.all(np.isfinite(grad)):
            break

        C_mat = cons_ev.jacobian if cons_ev is not None else None
        col_scales = _compute_variable_scales(cur_lens, merit_ev.jacobian, C_mat, 1e-8)
        g_s = grad * col_scales

        # Project scaled gradient into SVD nullspace of active constraints
        if cons_ev is not None and len(cons_ev.values) > 0:
            act_idx = [
                i
                for i, (k, v) in enumerate(zip(cons_ev.kinds, cons_ev.values))
                if k == "eq" or v > -1e-4
            ]
        else:
            act_idx = []

        if act_idx and C_mat is not None:
            C_s = C_mat[act_idx, :] * col_scales[None, :]
            row_n = np.linalg.norm(C_s, axis=1)
            row_n = np.where(row_n > 1e-14, row_n, 1.0)
            _, s_vals, Vt = np.linalg.svd(C_s / row_n[:, None], full_matrices=True)
            rank = int(np.sum(s_vals > 1e-10 * max(s_vals[0], 1e-15))) if s_vals.size > 0 else 0
            V2 = Vt[rank:, :].T
            if V2.shape[1] == 0:
                break
            d_s = -(V2 @ (V2.T @ g_s))
        else:
            d_s = -g_s

        d_norm = float(np.linalg.norm(d_s))
        if d_norm < 1e-12:
            break
        d_s_unit = d_s / d_norm

        accepted = False
        for step_mag in (0.15, 0.06, 0.02, 0.005):
            x_try = x + col_scales * (step_mag * d_s_unit)
            lens_try = cur_lens.with_variables(x_try)
            obj_t, _, mtf_t, merit_t, cons_t, mp_t = _eval_composite(lens_try, with_grad=False)
            if merit_t.valid_ray_ratio < 1.0 or not np.isfinite(obj_t):
                continue
            viol_t = _constraint_l1_violation(cons_t) if cons_t is not None else 0.0
            if obj_t < obj and viol_t <= max(base_viol + 1e-4, 1e-4):
                x = x_try
                cur_lens = lens_try
                obj, grad, mtf_ev, merit_ev, cons_ev, mp_ev = _eval_composite(cur_lens, with_grad=True)
                base_viol = _constraint_l1_violation(cons_ev) if cons_ev is not None else 0.0
                accepted = True
                break
        if not accepted:
            break

    # Final SVD manifold projection to eliminate O(||dx||^2) nonlinear constraint drift
    if constraint_spec is not None and cons_ev is not None and (
        cons_ev.max_eq_violation > 1e-6 or cons_ev.max_ineq_violation > 1e-6
    ):
        for _ in range(3):
            act_p = [
                i
                for i, (k, v) in enumerate(zip(cons_ev.kinds, cons_ev.values))
                if k == "eq" or v > 1e-7
            ]
            if not act_p or cons_ev.jacobian is None:
                break
            col_s = _compute_variable_scales(cur_lens, merit_ev.jacobian, cons_ev.jacobian, 1e-8)
            C_s = cons_ev.jacobian[act_p, :] * col_s[None, :]
            c_a = cons_ev.values[act_p]
            rn = np.linalg.norm(C_s, axis=1)
            rn = np.where(rn > 1e-14, rn, 1.0)
            U_p, s_p, Vt_p = np.linalg.svd(C_s / rn[:, None], full_matrices=False)
            if s_p.size == 0 or s_p[0] <= 1e-14:
                break
            r_p = int(np.sum(s_p > 1e-10 * s_p[0]))
            dx_p = col_s * (Vt_p[:r_p, :].T @ ((U_p[:, :r_p].T @ (-(c_a / rn))) / s_p[:r_p]))
            lens_p = cur_lens.with_variables(x + dx_p)
            obj_p, grad_p, mtf_p, merit_p, cons_p, mp_p = _eval_composite(lens_p, with_grad=True)
            if merit_p.valid_ray_ratio >= 1.0 and _constraint_l1_violation(cons_p) < _constraint_l1_violation(cons_ev):
                x = x + dx_p
                cur_lens = lens_p
                obj, grad, mtf_ev, merit_ev, cons_ev, mp_ev = obj_p, grad_p, mtf_p, merit_p, cons_p, mp_p
                if cons_ev.max_eq_violation < 1e-8 and cons_ev.max_ineq_violation < 1e-8:
                    break
            else:
                break

    return cur_lens, mtf_ev, mp_ev


class HybridOpticalPipeline:
    """Unified Track A + B + C AI-Enhanced Optical Optimization Pipeline."""

    def __init__(
        self,
        generator: ConditionalLensGenerator,
        l2o_network: L2ODampingNetwork | None = None,
        multiphysics_surrogate: MultiphysicsSurrogate | None = None,
        config: HybridPipelineConfig | None = None,
    ):
        self.generator = generator
        self.l2o_network = l2o_network or L2ODampingNetwork()
        self.multiphysics_surrogate = multiphysics_surrogate
        self.config = config or HybridPipelineConfig()
        self.mtf_engine = DifferentiableFFTMTF(grid_size=self.config.mtf_grid_size)

    def run(self, target_spec: TargetOpticalSpec) -> HybridOptimizationReport:
        t0 = time.perf_counter()
        cfg = self.config
        l2o_cfg = cfg.l2o_config or L2ODLSConfig(
            max_cycles=25,
            lambda_init=5e-2,
            n_rings=3,
            n_arms=6,
        )
        l2o_opt = L2ODLSOptimizer(self.l2o_network, l2o_cfg)

        # Stage 1 (Track B + Track A): Conditional generation -> projection -> L2O-DLS refinement
        proposal = self.generator.propose_and_refine(
            target_spec=target_spec,
            n_candidates=cfg.n_candidates,
            top_k=cfg.top_k_refine,
            optimizer=l2o_opt,
            latent_scale=cfg.latent_scale,
            seed=cfg.seed,
        )
        lens_pre = proposal.best_result.lens

        # Stage 2 (Track C): Evaluate FFT PSF/MTF + Multiphysics surrogate & optional polish
        mtf_before = self.mtf_engine.evaluate(
            lens_pre, target_freq_lpmm=cfg.mtf_target_freq_lpmm, with_grad=False
        )
        mp_before = (
            self.multiphysics_surrogate.predict_with_grad(lens_pre.get_variable_vector())
            if (self.multiphysics_surrogate is not None and self.multiphysics_surrogate.is_fitted)
            else None
        )

        spec = target_spec.constraint_spec or ConstraintSpec(
            efl_target=target_spec.efl_target,
            ttl_max=target_spec.ttl_max,
            bfl_min=target_spec.bfl_min,
        )
        if cfg.mtf_polish_steps > 0:
            lens_final, mtf_after, mp_after = constrained_mtf_multiphysics_polish(
                lens=lens_pre,
                constraint_spec=spec,
                mtf_engine=self.mtf_engine,
                target_freq_lpmm=cfg.mtf_target_freq_lpmm,
                multiphysics_surrogate=self.multiphysics_surrogate,
                n_steps=cfg.mtf_polish_steps,
                mtf_weight=cfg.mtf_weight,
                multiphysics_weight=cfg.multiphysics_weight,
            )
        else:
            lens_final, mtf_after, mp_after = lens_pre, mtf_before, mp_before

        m_final = evaluate_merit(lens_final, n_rings=l2o_cfg.n_rings, n_arms=l2o_cfg.n_arms, with_grad=False)
        c_final = evaluate_constraints(lens_final, spec, with_grad=False, trace=m_final.trace)

        return HybridOptimizationReport(
            best_lens=lens_final,
            seq_export=lens_final.to_seq_string(),
            proposal_result=proposal,
            mtf_before_polish=mtf_before,
            mtf_after_polish=mtf_after,
            multiphysics_before=mp_before,
            multiphysics_after=mp_after,
            final_rms_spot_um=m_final.mean_rms_spot_um,
            final_merit=m_final.merit,
            max_eq_violation=c_final.max_eq_violation,
            max_ineq_violation=c_final.max_ineq_violation,
            elapsed_sec=time.perf_counter() - t0,
        )
