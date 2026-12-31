"""Track A: L2O Neural Damping & Low-Rank Preconditioner for KKT-DLS (float64).

Generalizes the per-variable-group damping structure uncovered in Phase 3
reverse engineering into a scale-invariant Learning-to-Optimize (L2O) policy:

1. Scale-Invariant Feature Extraction (`extract_l2o_features`):
   - Global state features: singular value spectrum of J_s, condition number
     log10(kappa), merit/gradient norms, previous gain ratio rho_{t-1},
     active constraint ratio, previous damping.
   - Per-variable features: optical parameter group encoding (curvature,
     thickness, conic, asphere_low, asphere_high), normalized gradient
     dominance, Hessian diagonal leverage, off-diagonal coupling ratio, and
     previous step activity.

2. Neural Damping & Low-Rank Preconditioner (`L2ODampingNetwork`):
   - Pure NumPy float64 MLP with exact analytical backpropagation (works across
     PC & mobile cloud sandbox with zero PyTorch requirement).
   - Outputs per-variable adaptive damping vector `lambda_vec in R_{>0}^N`,
     neural-gated low-rank curvature/spectral preconditioner weights, and an
     adaptive trust-region multiplier.

3. Two-Stage Training Pipeline:
   - Stage 1 (`train_stage1_imitation`): Supervised imitation warm-start from
     Phase 3 trajectory datasets (`data/trajectories/*.json` + System ID reports).
   - Stage 2 (`train_stage2_unrolled`): Unrolled multi-cycle convergence
     acceleration fine-tuning directly minimizing optical merit trajectories.

4. Constrained Preconditioned KKT Solver (`solve_preconditioned_kkt_step`,
   `L2ODLSOptimizer`):
   - Preserves exact SVD Range-Nullspace constraint satisfaction (< 1e-10) and
     active-set dual feasibility while accelerating convergence on high-order
     aspheric lenses (e.g., Mobile 6P, N=54).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
from scipy.optimize import minimize

from src.raytracer import (
    ConstraintEvaluation,
    ConstraintSpec,
    LensSystem,
    MeritEvaluation,
    evaluate_constraints,
    evaluate_merit,
)
from src.optimizer.codev_dls_repro import (
    DLSConfig,
    IterationLog,
    OptimizationResult,
    _compute_variable_scales,
    _constraint_l1_violation,
    _solve_spd_safe,
)
from src.reverse_engineering.synthetic_oracle import variable_group_of
from src.reverse_engineering.trajectory_schema import TrajectoryDataset


GROUP_NAMES: tuple[str, ...] = (
    "curvature",
    "thickness",
    "conic",
    "asphere_low",
    "asphere_high",
)
GROUP_TO_IDX: dict[str, int] = {g: i for i, g in enumerate(GROUP_NAMES)}

GLOBAL_FEAT_DIM = 8
VAR_FEAT_DIM = 9  # 5 group one-hot + 4 continuous scale-invariant stats


@dataclass
class L2OFeatures:
    """Scale-invariant global and per-variable state features at cycle t."""

    global_feat: np.ndarray          # shape (GLOBAL_FEAT_DIM,)
    var_feat: np.ndarray             # shape (N, VAR_FEAT_DIM)
    cond_log10: float
    sigma_max: float
    sigma_min: float
    top_right_singular_vecs: np.ndarray  # shape (N, k_modes) for spectral preconditioning
    top_singular_vals: np.ndarray        # shape (k_modes,)


@dataclass
class L2OPrediction:
    """Output of `L2ODampingNetwork.forward`."""

    damping_vec: np.ndarray          # shape (N,) positive diagonal damping
    base_lambda: float
    low_rank_gain: float             # weight for neural-gated low-rank secant/spectral term
    spectral_weights: np.ndarray     # shape (rank_k,) positive weights on top singular modes
    trust_scale: float               # multiplier on trust-region step cap


@dataclass
class L2ODLSConfig(DLSConfig):
    """Configuration for L2O-accelerated KKT-DLS optimization."""

    low_rank_k: int = 4
    secant_history: int = 4
    # Lean neural-centered IMP bracket (fewer wasted trial evaluations per cycle)
    imp_lambda_factors: tuple[float, ...] = (0.2, 0.6, 1.0, 2.5)
    # Allow slightly broader trust region when neural policy sees well-conditioned basin
    max_scaled_step: float = 3.5
    use_low_rank_precond: bool = True
    # Optional early-stop target merit (for cycles-to-target benchmarking)
    target_merit: float | None = None


@dataclass
class TrainingHistory:
    """Training loss history for Stage 1 (imitation) or Stage 2 (unrolled)."""

    stage: str
    losses: list[float]
    initial_loss: float
    final_loss: float
    elapsed_sec: float


def extract_l2o_features(
    lens: LensSystem,
    f: np.ndarray,
    J: np.ndarray,
    col_scales: np.ndarray,
    prev_lambda: float,
    prev_gain_ratio: float,
    active_constraint_count: int,
    total_constraint_count: int,
    prev_dx_scaled: np.ndarray | None = None,
    rank_k: int = 4,
) -> L2OFeatures:
    """Extract scale-invariant global and per-variable optical optimization features."""
    n_vars = J.shape[1]
    J_s = J * col_scales[None, :]
    H_s = J_s.T @ J_s
    g_s = J_s.T @ f

    # Singular value spectrum of scaled Jacobian J_s
    _, s_vals, Vt = np.linalg.svd(J_s, full_matrices=False)
    sigma_max = float(s_vals[0]) if s_vals.size > 0 else 1.0
    pos_s = s_vals[s_vals > 1e-14]
    sigma_min = float(pos_s[-1]) if pos_s.size > 0 else 1e-14
    cond_num = max(sigma_max / max(sigma_min, 1e-14), 1.0)
    cond_log10 = float(np.log10(cond_num))

    merit = float(0.5 * np.dot(f, f))
    grad_norm = float(np.linalg.norm(g_s))
    act_ratio = (
        float(active_constraint_count) / float(max(total_constraint_count, 1))
        if total_constraint_count > 0
        else 0.0
    )

    global_feat = np.array(
        [
            np.clip(np.log10(max(sigma_max, 1e-12)) / 4.0, -3.0, 3.0),
            np.clip(np.log10(max(sigma_min, 1e-12)) / 6.0, -3.0, 3.0),
            np.clip(cond_log10 / 8.0, 0.0, 3.0),
            np.clip(np.log10(max(merit, 1e-15)) / 8.0, -3.0, 2.0),
            np.clip(np.log10(max(grad_norm, 1e-15)) / 8.0, -3.0, 2.0),
            float(np.clip(prev_gain_ratio, -1.0, 2.0)),
            act_ratio,
            np.clip(np.log10(max(prev_lambda, 1e-12)) / 6.0, -2.0, 2.0),
        ],
        dtype=np.float64,
    )

    # Per-variable features
    meta = lens.variable_metadata()
    diag_H = np.maximum(np.diag(H_s), 1e-15)
    mean_diag = float(np.mean(diag_H))
    abs_g = np.abs(g_s)
    g_scale = max(float(np.linalg.norm(abs_g)), 1e-15)

    # Off-diagonal coupling ratio per variable
    H_off = H_s - np.diag(np.diag(H_s))
    off_norm = np.linalg.norm(H_off, axis=1)
    coupling_ratio = off_norm / (diag_H + 1e-12)

    if prev_dx_scaled is not None and prev_dx_scaled.shape == (n_vars,):
        dx_abs = np.abs(prev_dx_scaled)
        dx_norm = max(float(np.linalg.norm(dx_abs)), 1e-15)
        step_act = np.log10(dx_abs / dx_norm + 1e-6) / 6.0
    else:
        step_act = np.zeros(n_vars, dtype=np.float64)

    var_feat = np.zeros((n_vars, VAR_FEAT_DIM), dtype=np.float64)
    for j, m in enumerate(meta):
        grp = variable_group_of(m.kind)
        if grp in GROUP_TO_IDX:
            var_feat[j, GROUP_TO_IDX[grp]] = 1.0
        var_feat[j, 5] = float(np.clip(np.log10(abs_g[j] / g_scale + 1e-8) / 4.0, -2.5, 1.0))
        var_feat[j, 6] = float(np.clip(np.log10(diag_H[j] / max(mean_diag, 1e-15) + 1e-8) / 4.0, -2.5, 2.0))
        var_feat[j, 7] = float(np.clip(np.log10(coupling_ratio[j] + 1e-4) / 3.0, -2.0, 2.5))
        var_feat[j, 8] = float(np.clip(step_act[j], -2.0, 1.0))

    # Extract top-k smallest non-trivial or highest-leverage right singular directions
    k_eff = min(rank_k, Vt.shape[0])
    top_v = Vt[:k_eff, :].T.copy()  # (N, k_eff)
    top_s = s_vals[:k_eff].copy()

    return L2OFeatures(
        global_feat=global_feat,
        var_feat=var_feat,
        cond_log10=cond_log10,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        top_right_singular_vecs=top_v,
        top_singular_vals=top_s,
    )


class L2ODampingNetwork:
    """Scale-invariant float64 MLP predicting per-variable damping & low-rank preconditioner.

    Architecture:
    - Per-variable branch: `[var_feat_j || global_feat] (17)` -> `Dense(hidden_var, tanh)` -> `Dense(1)`
      producing per-variable log-damping offset `delta_j`.
    - Global branch: `global_feat (8)` -> `Dense(hidden_glob, tanh)` -> `Dense(2 + rank_k)`
      producing:
        - `delta_log_lambda`: base damping shift relative to `prev_lambda`
        - `low_rank_logit`: gating gain for low-rank secant/curvature preconditioning
        - `spectral_logits[rank_k]`: weights on top singular modes
        - Plus a learned trust-region log-scale bias.
    """

    def __init__(
        self,
        hidden_var: int = 16,
        hidden_glob: int = 12,
        rank_k: int = 4,
        seed: int = 42,
    ):
        self.hidden_var = int(hidden_var)
        self.hidden_glob = int(hidden_glob)
        self.rank_k = int(rank_k)
        self.in_var = VAR_FEAT_DIM + GLOBAL_FEAT_DIM
        self.in_glob = GLOBAL_FEAT_DIM
        self.out_glob = 3 + self.rank_k  # [delta_log_lam, low_rank_gain, trust_logit, spectral_k...]

        rng = np.random.default_rng(seed)
        # Small Xavier initialization with physically sensible optical prior
        self.W1_v = rng.normal(0.0, np.sqrt(1.0 / self.in_var) * 0.25, size=(self.in_var, self.hidden_var))
        self.b1_v = np.zeros(self.hidden_var, dtype=np.float64)
        self.W2_v = rng.normal(0.0, np.sqrt(1.0 / self.hidden_var) * 0.15, size=(self.hidden_var, 1))
        self.b2_v = np.zeros(1, dtype=np.float64)

        self.W1_g = rng.normal(0.0, np.sqrt(1.0 / self.in_glob) * 0.25, size=(self.in_glob, self.hidden_glob))
        self.b1_g = np.zeros(self.hidden_glob, dtype=np.float64)
        self.W2_g = rng.normal(0.0, np.sqrt(1.0 / self.hidden_glob) * 0.15, size=(self.hidden_glob, self.out_glob))
        self.b2_g = np.zeros(self.out_glob, dtype=np.float64)

        # Physics-informed residual direct skip weights (initialized from Phase 3 insights:
        # gentle damping on curvatures, stronger stabilization on high-order aspheres &
        # coupled variables, and faster lambda decay when gain ratio is healthy).
        # [curvature, thickness, conic, asphere_low, asphere_high, grad_dom, diag_lev, coupling]
        self.group_log_bias = np.array([-0.65, -0.25, 0.0, 0.25, 0.55], dtype=np.float64)
        self.coupling_weight = np.array([0.35], dtype=np.float64)
        self.grad_boost_weight = np.array([-0.25], dtype=np.float64)
        # Global skip: [base_shift, gain_ratio_accel, cond_damp, low_rank_strength, trust_bias]
        self.policy_head = np.array([-0.85, -0.95, 0.30, 0.25, 0.25], dtype=np.float64)

    def _var_forward_with_cache(
        self, feat: L2OFeatures
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        n_vars = feat.var_feat.shape[0]
        g_rep = np.broadcast_to(feat.global_feat[None, :], (n_vars, GLOBAL_FEAT_DIM))
        x_v = np.concatenate([feat.var_feat, g_rep], axis=1)  # (N, 17)
        z1 = x_v @ self.W1_v + self.b1_v
        h1 = np.tanh(z1)
        mlp_out = (h1 @ self.W2_v + self.b2_v).reshape(-1)

        # Residual physics skip: group bias + coupling stabilization - gradient boost
        grp_term = feat.var_feat[:, :5] @ self.group_log_bias
        grad_term = self.grad_boost_weight[0] * feat.var_feat[:, 5]
        coup_term = self.coupling_weight[0] * np.maximum(feat.var_feat[:, 7], 0.0)
        raw_delta = mlp_out + grp_term + grad_term + coup_term
        delta = 2.5 * np.tanh(raw_delta / 2.5)  # smooth bounded log-offset in (-2.5, 2.5)
        cache = {"x_v": x_v, "h1": h1, "raw_delta": raw_delta, "var_feat": feat.var_feat}
        return delta, cache

    def _glob_forward_with_cache(
        self, feat: L2OFeatures
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        x_g = feat.global_feat  # (8,)
        z1 = x_g @ self.W1_g + self.b1_g
        h1 = np.tanh(z1)
        out = h1 @ self.W2_g + self.b2_g
        cache = {"x_g": x_g, "h1": h1}
        return out, cache

    def forward(
        self,
        feat: L2OFeatures,
        prev_lambda: float,
        lambda_min: float = 1e-9,
        lambda_max: float = 1e8,
    ) -> L2OPrediction:
        """Predict anisotropic damping vector, low-rank gain, and trust-region scale."""
        delta_var, _ = self._var_forward_with_cache(feat)
        glob_out, _ = self._glob_forward_with_cache(feat)

        # Global base log10-lambda shift combining MLP + smooth physics skip
        prev_gain_ratio = float(feat.global_feat[5])
        cond_scaled = float(feat.global_feat[2])
        delta_log10_lam = (
            float(np.tanh(glob_out[0]) * 1.2)
            + float(self.policy_head[0])
            + float(self.policy_head[1]) * float(np.clip(prev_gain_ratio - 0.5, -1.0, 1.0))
            + float(self.policy_head[2]) * max(cond_scaled - 0.5, 0.0)
        )
        delta_log10_lam = float(np.clip(delta_log10_lam, -2.5, 2.0))
        base_lambda = float(
            np.clip(prev_lambda * (10.0 ** delta_log10_lam), lambda_min, lambda_max)
        )

        # Per-variable damping vector (keep geometric mean anchored to base_lambda)
        delta_centered = delta_var - float(np.mean(delta_var))
        damping_vec = np.clip(base_lambda * np.exp(delta_centered), lambda_min, lambda_max)

        # Low-rank curvature preconditioner gain in (0, 1)
        lr_logit = float(glob_out[1]) + float(self.policy_head[3])
        low_rank_gain = float(1.0 / (1.0 + np.exp(-np.clip(lr_logit, -8.0, 8.0))))

        # Trust-region scale multiplier in [0.6, 1.8]
        tr_logit = float(glob_out[2]) + float(self.policy_head[4])
        trust_scale = float(0.6 + 1.2 / (1.0 + np.exp(-np.clip(tr_logit, -8.0, 8.0))))

        # Spectral mode weights (small positive weights for top singular directions)
        spec_logits = glob_out[3 : 3 + self.rank_k]
        spectral_weights = (0.05 * base_lambda) * (
            1.0 / (1.0 + np.exp(-np.clip(spec_logits, -8.0, 8.0)))
        )

        return L2OPrediction(
            damping_vec=damping_vec,
            base_lambda=base_lambda,
            low_rank_gain=low_rank_gain,
            spectral_weights=spectral_weights,
            trust_scale=trust_scale,
        )

    def get_policy_vector(self) -> np.ndarray:
        """Compact 12-D high-level policy vector for fast Stage 2 unrolled fine-tuning."""
        return np.concatenate(
            [
                self.group_log_bias,      # 5
                self.coupling_weight,     # 1
                self.grad_boost_weight,   # 1
                self.policy_head,         # 5
            ]
        ).astype(np.float64)

    def set_policy_vector(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64)
        self.group_log_bias = v[0:5].copy()
        self.coupling_weight = v[5:6].copy()
        self.grad_boost_weight = v[6:7].copy()
        self.policy_head = v[7:12].copy()

    def train_stage1_imitation(
        self,
        datasets: list[TrajectoryDataset],
        group_weight_targets: list[dict[str, float]] | None = None,
        epochs: int = 80,
        lr: float = 1.5e-2,
        n_rings: int = 2,
        n_arms: int = 4,
    ) -> TrainingHistory:
        """Stage 1: Supervised imitation warm-start on Phase 3 trajectory datasets.

        Extracts `(L2OFeatures, target_log_lambda, target_var_log_offsets)` from
        observed optimization trajectories and trains the float64 MLP via exact
        analytical backpropagation with Adam.
        """
        t0 = time.perf_counter()
        samples: list[tuple[L2OFeatures, float, np.ndarray]] = []

        for ds_idx, ds in enumerate(datasets):
            lens0 = ds.reconstruct_initial_lens()
            spec = ds.reconstruct_constraint_spec()
            meta = lens0.variable_metadata()
            n_vars = len(meta)

            # Target group damping weights (from Phase 3 report or oracle metadata)
            if group_weight_targets is not None and ds_idx < len(group_weight_targets):
                grp_w = group_weight_targets[ds_idx]
            else:
                grp_w = {
                    "curvature": 1.0,
                    "thickness": 2.0,
                    "conic": 2.0,
                    "asphere_low": 3.5,
                    "asphere_high": 7.0,
                }
            raw_log_w = np.array(
                [np.log(max(float(grp_w.get(variable_group_of(m.kind), 1.0)), 1e-3)) for m in meta],
                dtype=np.float64,
            )
            # Center per-variable log targets so geometric mean = 1.0
            target_delta = np.clip(raw_log_w - float(np.mean(raw_log_w)), -2.2, 2.2)

            prev_lam = 0.05
            prev_dx_s: np.ndarray | None = None
            prev_gain = 0.8

            for step in ds.steps:
                x_t = step.x_array
                dx_t = step.delta_x_array
                if len(x_t) != n_vars:
                    continue
                lens_t = lens0.with_variables(x_t)
                m_eval = evaluate_merit(lens_t, n_rings=n_rings, n_arms=n_arms, with_grad=True)
                c_eval = (
                    evaluate_constraints(lens_t, spec, with_grad=True, trace=m_eval.trace)
                    if spec is not None
                    else None
                )
                C_mat = c_eval.jacobian if c_eval is not None else None
                col_scales = _compute_variable_scales(lens_t, m_eval.jacobian, C_mat, 1e-8)

                act_cnt = len(step.active_constraints_reported or [])
                feat = extract_l2o_features(
                    lens=lens_t,
                    f=m_eval.residuals,
                    J=m_eval.jacobian,
                    col_scales=col_scales,
                    prev_lambda=prev_lam,
                    prev_gain_ratio=prev_gain,
                    active_constraint_count=act_cnt,
                    total_constraint_count=len(c_eval.names) if c_eval is not None else 0,
                    prev_dx_scaled=prev_dx_s,
                    rank_k=self.rank_k,
                )

                # Target log10 lambda shift: accelerate when merit dropped cleanly
                mb = step.merit_before if step.merit_before is not None else m_eval.merit
                ma = step.merit_after if step.merit_after is not None else mb
                merit_ratio = ma / max(mb, 1e-15)
                if merit_ratio < 0.7:
                    target_shift = -0.35
                elif merit_ratio < 0.98:
                    target_shift = -0.15
                else:
                    target_shift = 0.35

                samples.append((feat, target_shift, target_delta))
                prev_dx_s = dx_t / np.maximum(col_scales, 1e-15)
                prev_gain = float(np.clip(1.0 - merit_ratio, -0.5, 1.5))
                prev_lam = float(np.clip(prev_lam * (10.0 ** target_shift), 1e-7, 1e4))

        if not samples:
            return TrainingHistory("stage1_imitation", [], 0.0, 0.0, time.perf_counter() - t0)

        # Adam state over all trainable arrays
        param_names = [
            "W1_v", "b1_v", "W2_v", "b2_v",
            "W1_g", "b1_g", "W2_g", "b2_g",
            "group_log_bias", "coupling_weight", "grad_boost_weight", "policy_head",
        ]
        m_adam = {k: np.zeros_like(getattr(self, k)) for k in param_names}
        v_adam = {k: np.zeros_like(getattr(self, k)) for k in param_names}
        losses: list[float] = []

        for epoch in range(1, epochs + 1):
            grads = {k: np.zeros_like(getattr(self, k)) for k in param_names}
            total_loss = 0.0

            for feat, target_shift, target_delta in samples:
                # Forward variable branch
                delta_pred, cv = self._var_forward_with_cache(feat)
                delta_centered = delta_pred - float(np.mean(delta_pred))
                diff_v = delta_centered - target_delta
                n_v = float(len(diff_v))
                loss_v = float(np.mean(diff_v * diff_v))

                # Backprop through centering & tanh(raw/2.5)*2.5
                d_delta_c = (2.0 / n_v) * diff_v
                d_delta = d_delta_c - float(np.mean(d_delta_c))
                sech2 = 1.0 - np.tanh(cv["raw_delta"] / 2.5) ** 2
                d_raw = d_delta * sech2  # (N,)

                grads["group_log_bias"] += cv["var_feat"][:, :5].T @ d_raw
                grads["grad_boost_weight"][0] += float(np.dot(d_raw, cv["var_feat"][:, 5]))
                grads["coupling_weight"][0] += float(
                    np.dot(d_raw, np.maximum(cv["var_feat"][:, 7], 0.0))
                )

                # Backprop through variable MLP
                d_mlp = d_raw[:, None]  # (N, 1)
                grads["W2_v"] += cv["h1"].T @ d_mlp
                grads["b2_v"] += np.sum(d_mlp, axis=0)
                d_h1 = (d_mlp @ self.W2_v.T) * (1.0 - cv["h1"] ** 2)
                grads["W1_v"] += cv["x_v"].T @ d_h1
                grads["b1_v"] += np.sum(d_h1, axis=0)

                # Forward global branch
                g_out, cg = self._glob_forward_with_cache(feat)
                prev_gain = float(feat.global_feat[5])
                cond_s = float(feat.global_feat[2])
                g_act = float(np.clip(prev_gain - 0.5, -1.0, 1.0))
                c_act = max(cond_s - 0.5, 0.0)
                pred_shift = (
                    float(np.tanh(g_out[0]) * 1.2)
                    + float(self.policy_head[0])
                    + float(self.policy_head[1]) * g_act
                    + float(self.policy_head[2]) * c_act
                )
                diff_g = pred_shift - target_shift
                loss_g = float(diff_g * diff_g)

                d_pred_shift = 2.0 * diff_g
                grads["policy_head"][0] += d_pred_shift
                grads["policy_head"][1] += d_pred_shift * g_act
                grads["policy_head"][2] += d_pred_shift * c_act

                d_gout = np.zeros_like(g_out)
                d_gout[0] = d_pred_shift * 1.2 * (1.0 - np.tanh(g_out[0]) ** 2)
                grads["W2_g"] += np.outer(cg["h1"], d_gout)
                grads["b2_g"] += d_gout
                d_hg = (self.W2_g @ d_gout) * (1.0 - cg["h1"] ** 2)
                grads["W1_g"] += np.outer(cg["x_g"], d_hg)
                grads["b1_g"] += d_hg

                total_loss += loss_v + 0.5 * loss_g

            inv_n = 1.0 / float(len(samples))
            total_loss *= inv_n
            # Mild L2 weight decay on MLP weights
            for k in ("W1_v", "W2_v", "W1_g", "W2_g"):
                w = getattr(self, k)
                total_loss += 1e-4 * float(np.sum(w * w))
                grads[k] = grads[k] * inv_n + 2e-4 * w
            for k in ("b1_v", "b2_v", "b1_g", "b2_g", "group_log_bias", "coupling_weight", "grad_boost_weight", "policy_head"):
                grads[k] = grads[k] * inv_n

            # Adam update
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k in param_names:
                g = np.clip(grads[k], -5.0, 5.0)
                m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * g
                v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (g * g)
                m_hat = m_adam[k] / (1.0 - b1 ** epoch)
                v_hat = v_adam[k] / (1.0 - b2 ** epoch)
                setattr(self, k, getattr(self, k) - lr * m_hat / (np.sqrt(v_hat) + eps))

            losses.append(total_loss)

        return TrainingHistory(
            stage="stage1_imitation",
            losses=losses,
            initial_loss=losses[0],
            final_loss=losses[-1],
            elapsed_sec=time.perf_counter() - t0,
        )

    def train_stage2_unrolled(
        self,
        problems: list[tuple[LensSystem, ConstraintSpec | None]],
        unroll_cycles: int = 8,
        max_evals: int = 24,
        n_rings: int = 2,
        n_arms: int = 4,
    ) -> TrainingHistory:
        """Stage 2: Unrolled multi-step convergence acceleration fine-tuning.

        Directly minimizes cumulative log-Merit + final log-Merit across an
        unrolled `unroll_cycles`-step optimization rollout on optical lens
        benchmarks using Powell/Nelder-Mead over the compact 12-D policy head.
        """
        t0 = time.perf_counter()
        losses: list[float] = []
        best_vec = self.get_policy_vector().copy()
        best_loss = float("inf")

        def _unrolled_loss(vec: np.ndarray) -> float:
            nonlocal best_loss, best_vec
            clipped = np.clip(vec, -2.5, 2.5)
            self.set_policy_vector(clipped)
            cfg = L2ODLSConfig(
                max_cycles=unroll_cycles,
                lambda_init=1e-1,
                n_rings=n_rings,
                n_arms=n_arms,
                imp_lambda_factors=(0.25, 1.0, 2.5),
            )
            opt = L2ODLSOptimizer(self, cfg)
            total = 0.0
            for lens_p, spec_p in problems:
                res = opt.optimize(lens_p, spec_p)
                init_m = max(res.initial_merit, 1e-15)
                if res.history:
                    area = float(
                        np.mean([np.log10(max(h.merit, 1e-15) / init_m) for h in res.history])
                    )
                else:
                    area = 0.0
                final_term = float(np.log10(max(res.final_merit, 1e-15) / init_m))
                viol_pen = 50.0 * (res.max_eq_violation + res.max_ineq_violation)
                total += 0.65 * final_term + 0.35 * area + viol_pen
            val = total / float(max(len(problems), 1))
            losses.append(val)
            if val < best_loss:
                best_loss = val
                best_vec = clipped.copy()
            return val

        x0 = self.get_policy_vector().copy()
        minimize(
            _unrolled_loss,
            x0,
            method="Nelder-Mead",
            options={"maxfev": max_evals, "xatol": 1e-2, "fatol": 1e-3},
        )
        self.set_policy_vector(best_vec)

        return TrainingHistory(
            stage="stage2_unrolled",
            losses=losses,
            initial_loss=losses[0] if losses else 0.0,
            final_loss=best_loss,
            elapsed_sec=time.perf_counter() - t0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_var": self.hidden_var,
            "hidden_glob": self.hidden_glob,
            "rank_k": self.rank_k,
            "W1_v": self.W1_v.tolist(),
            "b1_v": self.b1_v.tolist(),
            "W2_v": self.W2_v.tolist(),
            "b2_v": self.b2_v.tolist(),
            "W1_g": self.W1_g.tolist(),
            "b1_g": self.b1_g.tolist(),
            "W2_g": self.W2_g.tolist(),
            "b2_g": self.b2_g.tolist(),
            "group_log_bias": self.group_log_bias.tolist(),
            "coupling_weight": self.coupling_weight.tolist(),
            "grad_boost_weight": self.grad_boost_weight.tolist(),
            "policy_head": self.policy_head.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "L2ODampingNetwork":
        net = cls(
            hidden_var=int(data["hidden_var"]),
            hidden_glob=int(data["hidden_glob"]),
            rank_k=int(data["rank_k"]),
        )
        for key in (
            "W1_v", "b1_v", "W2_v", "b2_v",
            "W1_g", "b1_g", "W2_g", "b2_g",
            "group_log_bias", "coupling_weight", "grad_boost_weight", "policy_head",
        ):
            setattr(net, key, np.asarray(data[key], dtype=np.float64))
        return net

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "L2ODampingNetwork":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def solve_preconditioned_kkt_step(
    f: np.ndarray,
    J: np.ndarray,
    c_active: np.ndarray,
    C_active: np.ndarray,
    damping_vec: np.ndarray,
    col_scales: np.ndarray,
    low_rank_U: np.ndarray | None = None,
    low_rank_w: np.ndarray | None = None,
    svd_rcond: float = 1e-10,
    max_scaled_step: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve preconditioned KKT-DLS subproblem via exact SVD Range-Nullspace projection.

    Minimizes:
        0.5 * ||f + J S dx_s||_2^2 + 0.5 * dx_s^T (diag(damping_vec) + U diag(w) U^T) dx_s
    subject to:
        C_active S dx_s + c_active = 0
    """
    f = np.asarray(f, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    col_scales = np.asarray(col_scales, dtype=np.float64)
    damping_vec = np.asarray(damping_vec, dtype=np.float64)
    n_vars = J.shape[1]

    J_s = J * col_scales[None, :]
    H_s = J_s.T @ J_s
    g_s = J_s.T @ f
    H_eff = H_s + np.diag(damping_vec)
    if low_rank_U is not None and low_rank_w is not None and low_rank_U.shape[1] > 0:
        # Enforce symmetric PSD low-rank preconditioner term
        w_pos = np.maximum(np.asarray(low_rank_w, dtype=np.float64), 0.0)
        H_eff = H_eff + (low_rank_U * w_pos[None, :]) @ low_rank_U.T
    H_eff = 0.5 * (H_eff + H_eff.T)

    m_act = 0 if c_active is None else len(c_active)
    if m_act == 0:
        dx_s = _solve_spd_safe(H_eff, -g_s)
        if max_scaled_step is not None:
            norm_s = float(np.linalg.norm(dx_s))
            if norm_s > max_scaled_step:
                dx_s = dx_s * (max_scaled_step / norm_s)
        return col_scales * dx_s, np.zeros((0,), dtype=np.float64), dx_s

    c_act = np.asarray(c_active, dtype=np.float64)
    C_s = np.asarray(C_active, dtype=np.float64) * col_scales[None, :]

    row_norms = np.linalg.norm(C_s, axis=1)
    row_norms_safe = np.where(row_norms > 1e-14, row_norms, 1.0)
    C_hat = C_s / row_norms_safe[:, None]
    c_hat = c_act / row_norms_safe

    U, s_vals, Vt = np.linalg.svd(C_hat, full_matrices=True)
    if s_vals.size == 0 or s_vals[0] <= 1e-14:
        dx_s = _solve_spd_safe(H_eff, -g_s)
        return col_scales * dx_s, np.zeros((m_act,), dtype=np.float64), dx_s

    rank = int(np.sum(s_vals > svd_rcond * s_vals[0]))
    U_r = U[:, :rank]
    s_r = s_vals[:rank]
    V_1 = Vt[:rank, :].T
    V_2 = Vt[rank:, :].T

    # 1. Minimum-norm range-space constraint restoration step
    dx_s1 = V_1 @ ((U_r.T @ (-c_hat)) / s_r)
    if max_scaled_step is not None:
        norm_1 = float(np.linalg.norm(dx_s1))
        if norm_1 > max_scaled_step:
            dx_s1 = dx_s1 * (max_scaled_step / norm_1)

    # 2. Preconditioned nullspace optimization step
    if V_2.shape[1] > 0:
        H_red = V_2.T @ H_eff @ V_2
        rhs_red = -(V_2.T @ (g_s + H_eff @ dx_s1))
        z = _solve_spd_safe(H_red, rhs_red)
        dx_s2 = V_2 @ z
        if max_scaled_step is not None:
            rem_cap = np.sqrt(max(max_scaled_step ** 2 - float(np.dot(dx_s1, dx_s1)), 0.0))
            norm_2 = float(np.linalg.norm(dx_s2))
            if norm_2 > rem_cap and rem_cap > 0.0:
                dx_s2 = dx_s2 * (rem_cap / norm_2)
        dx_s = dx_s1 + dx_s2
    else:
        dx_s = dx_s1

    # 3. Exact Lagrange multipliers from preconditioned KKT stationarity
    residual_stat = g_s + H_eff @ dx_s
    mu_hat = -(U_r @ ((V_1.T @ residual_stat) / s_r))
    mu = mu_hat / row_norms_safe

    return col_scales * dx_s, mu, dx_s


def _build_low_rank_preconditioner(
    feat: L2OFeatures,
    pred: L2OPrediction,
    secant_pairs: list[tuple[np.ndarray, np.ndarray]],
    H_s: np.ndarray,
    use_low_rank: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Assemble neural-gated low-rank PSD curvature correction U diag(w) U^T.

    Combines:
    - Spectral damping along top singular directions of J_s (predicted by network)
    - Damped second-order residual curvature from recent (s_k, y_k) secant pairs
      where `y_res = y_k - H_s s_k` captures the non-zero-residual Hessian term
      `sum_m f_m nabla^2 f_m` neglected by standard Gauss-Newton DLS.
    """
    if not use_low_rank:
        return None, None

    cols: list[np.ndarray] = []
    weights: list[float] = []

    # 1. Neural spectral mode weights
    k_spec = min(feat.top_right_singular_vecs.shape[1], len(pred.spectral_weights))
    for i in range(k_spec):
        w_i = float(pred.spectral_weights[i])
        if w_i > 1e-14:
            cols.append(feat.top_right_singular_vecs[:, i])
            weights.append(w_i)

    # 2. Neural-gated positive secant curvature memory (exact missing 2nd-order term)
    gain = float(pred.low_rank_gain)
    if gain > 1e-4 and secant_pairs:
        for s_k, y_k in secant_pairs:
            # Excess curvature beyond Gauss-Newton H_s
            y_excess = y_k - H_s @ s_k
            sy = float(np.dot(s_k, y_excess))
            ss = float(np.dot(s_k, s_k))
            if sy > 1e-12 * max(ss, 1e-12):
                # Safe rank-1 PSD update: (y_excess y_excess^T) / (s^T y_excess)
                yn = float(np.linalg.norm(y_excess))
                if yn > 1e-12:
                    u = y_excess / yn
                    # Cap weight to avoid destabilizing step
                    w_sec = min(gain * (yn * yn / sy), 25.0 * pred.base_lambda + 1.0)
                    cols.append(u)
                    weights.append(float(w_sec))

    if not cols:
        return None, None
    return np.column_stack(cols), np.asarray(weights, dtype=np.float64)


class L2ODLSOptimizer:
    """L2O-Accelerated Constrained KKT-DLS Optimizer (Track A).

    Replaces uniform scalar damping and fixed heuristic schedules with
    `L2ODampingNetwork` per-variable anisotropic damping + neural-gated
    low-rank curvature preconditioning while preserving exact SVD KKT
    constraint satisfaction.
    """

    def __init__(
        self,
        network: L2ODampingNetwork | None = None,
        config: L2ODLSConfig | None = None,
    ):
        self.network = network or L2ODampingNetwork()
        self.config = config or L2ODLSConfig()
        self.last_damping_spreads: list[float] = []
        self.last_cond_log10: list[float] = []

    def _eval_state(
        self,
        lens: LensSystem,
        spec: ConstraintSpec | None,
        with_grad: bool,
    ) -> tuple[MeritEvaluation, ConstraintEvaluation]:
        cfg = self.config
        merit_eval = evaluate_merit(
            lens,
            n_rings=cfg.n_rings,
            n_arms=cfg.n_arms,
            mode=cfg.merit_mode,
            reference=cfg.reference,
            opd_weight=cfg.opd_weight,
            with_grad=with_grad,
        )
        if spec is not None:
            cons_eval = evaluate_constraints(
                lens, spec, with_grad=with_grad, trace=merit_eval.trace
            )
        else:
            n_vars = len(lens.variable_metadata())
            cons_eval = ConstraintEvaluation(
                names=[],
                kinds=[],
                values=np.zeros((0,), dtype=np.float64),
                jacobian=np.zeros((0, n_vars), dtype=np.float64) if with_grad else None,
                max_eq_violation=0.0,
                max_ineq_violation=0.0,
            )
        return merit_eval, cons_eval

    def _solve_active_set_step(
        self,
        f: np.ndarray,
        J: np.ndarray,
        cons: ConstraintEvaluation,
        working_ineq: set[int],
        damping_vec: np.ndarray,
        col_scales: np.ndarray,
        low_rank_U: np.ndarray | None,
        low_rank_w: np.ndarray | None,
        max_step: float,
    ) -> tuple[np.ndarray, np.ndarray, list[int], set[int], np.ndarray]:
        cfg = self.config
        eq_indices = [i for i, k in enumerate(cons.kinds) if k == "eq"]
        ineq_indices = [i for i, k in enumerate(cons.kinds) if k == "ineq"]

        ws = set(working_ineq)
        for i in ineq_indices:
            if cons.values[i] > cfg.constraint_tol * 0.1:
                ws.add(i)

        dx = np.zeros(J.shape[1], dtype=np.float64)
        dx_s = np.zeros(J.shape[1], dtype=np.float64)
        mu = np.zeros(0, dtype=np.float64)
        active_idx: list[int] = []

        for _ in range(cfg.max_active_set_iters):
            active_idx = eq_indices + sorted(ws)
            if active_idx:
                c_act = cons.values[active_idx]
                C_act = cons.jacobian[active_idx, :]
            else:
                c_act = np.zeros((0,), dtype=np.float64)
                C_act = np.zeros((0, J.shape[1]), dtype=np.float64)

            dx, mu, dx_s = solve_preconditioned_kkt_step(
                f=f,
                J=J,
                c_active=c_act,
                C_active=C_act,
                damping_vec=damping_vec,
                col_scales=col_scales,
                low_rank_U=low_rank_U,
                low_rank_w=low_rank_w,
                svd_rcond=cfg.svd_rcond,
                max_scaled_step=max_step,
            )

            worst_add = None
            worst_pred = cfg.constraint_tol * 0.1
            for i in ineq_indices:
                if i in ws:
                    continue
                pred_val = float(cons.values[i] + cons.jacobian[i, :] @ dx)
                if pred_val > worst_pred:
                    worst_pred = pred_val
                    worst_add = i
            if worst_add is not None:
                ws.add(worst_add)
                continue

            n_eq = len(eq_indices)
            worst_drop = None
            worst_mu = -1e-9
            for local_pos, global_i in enumerate(active_idx[n_eq:], start=n_eq):
                if mu[local_pos] < worst_mu and cons.values[global_i] <= cfg.constraint_tol:
                    worst_mu = float(mu[local_pos])
                    worst_drop = global_i
            if worst_drop is not None:
                ws.remove(worst_drop)
                continue
            break

        return dx, mu, active_idx, ws, dx_s

    def optimize(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
    ) -> OptimizationResult:
        """Run L2O-accelerated Constrained KKT-DLS optimization."""
        t_start = time.perf_counter()
        cfg = self.config
        cur_lens = lens.clone()
        x = cur_lens.get_variable_vector()

        merit_eval, cons_eval = self._eval_state(cur_lens, constraint_spec, with_grad=True)
        initial_merit = merit_eval.merit
        initial_rms = merit_eval.mean_rms_spot_um

        lam = float(cfg.lambda_init)
        penalty_rho = 0.0
        working_ineq: set[int] = set()
        history: list[IterationLog] = []
        secant_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        prev_dx_scaled: np.ndarray | None = None
        prev_g_s: np.ndarray | None = None
        prev_gain_ratio = 0.8

        self.last_damping_spreads = []
        self.last_cond_log10 = []
        converged = False
        stop_reason = "max_cycles"

        for cycle in range(1, cfg.max_cycles + 1):
            f = merit_eval.residuals
            J = merit_eval.jacobian
            C = cons_eval.jacobian
            col_scales = _compute_variable_scales(cur_lens, J, C, cfg.scale_floor)
            J_s = J * col_scales[None, :]
            H_s = J_s.T @ J_s
            g_s = J_s.T @ f

            # Update low-rank secant memory in scaled coordinates
            if prev_dx_scaled is not None and prev_g_s is not None:
                y_s = g_s - prev_g_s
                if np.all(np.isfinite(y_s)) and np.linalg.norm(prev_dx_scaled) > 1e-12:
                    secant_pairs.append((prev_dx_scaled.copy(), y_s.copy()))
                    if len(secant_pairs) > cfg.secant_history:
                        secant_pairs.pop(0)

            cur_viol = _constraint_l1_violation(cons_eval)
            is_feasible = (
                cons_eval.max_eq_violation <= cfg.constraint_tol
                and cons_eval.max_ineq_violation <= cfg.constraint_tol
            )

            # Extract scale-invariant L2O features & run neural policy
            feat = extract_l2o_features(
                lens=cur_lens,
                f=f,
                J=J,
                col_scales=col_scales,
                prev_lambda=lam,
                prev_gain_ratio=prev_gain_ratio,
                active_constraint_count=len(working_ineq)
                + sum(1 for k in cons_eval.kinds if k == "eq"),
                total_constraint_count=len(cons_eval.names),
                prev_dx_scaled=prev_dx_scaled,
                rank_k=self.network.rank_k,
            )
            pred = self.network.forward(
                feat,
                prev_lambda=lam,
                lambda_min=cfg.lambda_min,
                lambda_max=cfg.lambda_max,
            )
            self.last_damping_spreads.append(
                float(np.max(pred.damping_vec) / max(np.min(pred.damping_vec), 1e-15))
            )
            self.last_cond_log10.append(feat.cond_log10)

            low_rank_U, low_rank_w = _build_low_rank_preconditioner(
                feat=feat,
                pred=pred,
                secant_pairs=secant_pairs,
                H_s=H_s,
                use_low_rank=cfg.use_low_rank_precond,
            )
            eff_max_step = cfg.max_scaled_step * pred.trust_scale

            # Check KKT optimality
            _, mu_probe, active_probe, _, _ = self._solve_active_set_step(
                f,
                J,
                cons_eval,
                working_ineq,
                damping_vec=np.full(J.shape[1], min(pred.base_lambda, 1e-6), dtype=np.float64),
                col_scales=col_scales,
                low_rank_U=None,
                low_rank_w=None,
                max_step=eff_max_step,
            )
            if len(active_probe) > 0:
                kkt_grad = merit_eval.gradient + C[active_probe, :].T @ mu_probe
            else:
                kkt_grad = merit_eval.gradient
            kkt_grad_norm = float(np.linalg.norm(kkt_grad * col_scales))

            if is_feasible and kkt_grad_norm < cfg.grad_tol and cycle > 1:
                converged = True
                stop_reason = "kkt_grad_tol"
                break

            # Neural-centered IMP candidate search (scales the anisotropic vector cleanly)
            best_cand = None
            best_score = float("inf")

            for factor in cfg.imp_lambda_factors:
                cand_damping = np.clip(pred.damping_vec * factor, cfg.lambda_min, cfg.lambda_max)
                cand_lam_scalar = float(np.clip(pred.base_lambda * factor, cfg.lambda_min, cfg.lambda_max))
                cand_lr_w = (low_rank_w * factor) if low_rank_w is not None else None

                dx_c, mu_c, act_idx_c, ws_c, dx_s_c = self._solve_active_set_step(
                    f,
                    J,
                    cons_eval,
                    working_ineq,
                    damping_vec=cand_damping,
                    col_scales=col_scales,
                    low_rank_U=low_rank_U,
                    low_rank_w=cand_lr_w,
                    max_step=eff_max_step,
                )
                step_norm_c = float(np.linalg.norm(dx_c))
                if not np.all(np.isfinite(dx_c)) or step_norm_c == 0.0:
                    continue

                max_mu = float(np.max(np.abs(mu_c))) if len(mu_c) > 0 else 0.0
                min_rho = 1.0 if cur_viol > 1e-2 else max(1e-3, 0.5 * merit_eval.merit)
                target_rho = max(2.5 * max_mu, min_rho)
                if penalty_rho == 0.0:
                    eff_rho = target_rho
                elif cur_viol <= cfg.constraint_tol * 10.0:
                    eff_rho = max(target_rho, 0.5 * penalty_rho)
                else:
                    eff_rho = max(penalty_rho, target_rho)
                base_l1 = merit_eval.merit + eff_rho * cur_viol

                # Predicted linear-model merit decrease for gain ratio rho_t
                pred_f = f + J @ dx_c
                pred_dec = max(merit_eval.merit - float(0.5 * np.dot(pred_f, pred_f)), 1e-18)

                for alpha in cfg.backtrack_alphas:
                    x_try = x + alpha * dx_c
                    lens_try = cur_lens.with_variables(x_try)
                    m_try, c_try = self._eval_state(lens_try, constraint_spec, with_grad=False)
                    if m_try.valid_ray_ratio < cfg.min_valid_ray_ratio or not np.isfinite(m_try.merit):
                        continue

                    viol_try = _constraint_l1_violation(c_try)
                    score_try = m_try.merit + eff_rho * viol_try
                    improved = (score_try < base_l1) or (
                        cur_viol > cfg.constraint_tol and viol_try < 0.9 * cur_viol
                    )
                    if improved and score_try < best_score:
                        actual_dec = merit_eval.merit - m_try.merit
                        gain_ratio_c = float(actual_dec / max(alpha * pred_dec, 1e-18))
                        best_score = score_try
                        best_cand = (
                            x_try,
                            alpha * dx_c,
                            alpha * dx_s_c,
                            cand_lam_scalar,
                            alpha,
                            eff_rho,
                            mu_c,
                            act_idx_c,
                            ws_c,
                            gain_ratio_c,
                        )
                    if alpha == 1.0 and improved:
                        break

            if best_cand is None:
                if lam >= cfg.lambda_max * 0.99:
                    converged = is_feasible
                    stop_reason = "damping_saturated"
                    break
                lam = min(lam * 10.0, cfg.lambda_max)
                prev_gain_ratio = -0.5
                continue

            (
                x_new,
                dx_used,
                dx_s_used,
                lam_used,
                alpha_used,
                eff_rho,
                mu_used,
                act_idx_used,
                ws_new,
                gain_ratio_used,
            ) = best_cand

            prev_merit = merit_eval.merit
            prev_viol = cur_viol
            prev_dx_scaled = dx_s_used
            prev_g_s = g_s
            prev_gain_ratio = float(np.clip(gain_ratio_used, -1.0, 2.0))

            x = x_new
            cur_lens = cur_lens.with_variables(x)
            merit_eval, cons_eval = self._eval_state(cur_lens, constraint_spec, with_grad=True)
            working_ineq = ws_new
            penalty_rho = eff_rho
            lam = float(np.clip(lam_used, cfg.lambda_min, cfg.lambda_max))

            act_names = [cons_eval.names[i] for i in act_idx_used]
            mu_map = {cons_eval.names[i]: float(m_val) for i, m_val in zip(act_idx_used, mu_used)}
            step_norm = float(np.linalg.norm(dx_used))

            history.append(
                IterationLog(
                    cycle=cycle,
                    merit=merit_eval.merit,
                    mean_rms_spot_um=merit_eval.mean_rms_spot_um,
                    rms_spot_um_by_field=list(merit_eval.rms_spot_um_by_field),
                    max_eq_violation=cons_eval.max_eq_violation,
                    max_ineq_violation=cons_eval.max_ineq_violation,
                    lambda_used=lam_used,
                    alpha_used=alpha_used,
                    step_norm=step_norm,
                    grad_norm=kkt_grad_norm,
                    valid_ray_ratio=merit_eval.valid_ray_ratio,
                    active_constraints=act_names,
                    lagrange_multipliers=mu_map,
                    x=x.copy(),
                    delta_x=dx_used.copy(),
                )
            )

            now_feasible = (
                cons_eval.max_eq_violation <= cfg.constraint_tol
                and cons_eval.max_ineq_violation <= cfg.constraint_tol
            )
            if cfg.target_merit is not None and now_feasible and merit_eval.merit <= cfg.target_merit:
                converged = True
                stop_reason = "target_merit_reached"
                break

            rel_merit_change = abs(prev_merit - merit_eval.merit) / max(prev_merit, 1e-15)
            viol_change = abs(prev_viol - _constraint_l1_violation(cons_eval))
            if now_feasible and (
                step_norm < cfg.step_tol
                or (rel_merit_change < cfg.merit_rel_tol and viol_change < cfg.constraint_tol)
            ):
                converged = True
                stop_reason = "converged"
                break

        # Final exact constraint-manifold SVD projection polish
        if constraint_spec is not None and (
            cons_eval.max_eq_violation > cfg.constraint_tol
            or cons_eval.max_ineq_violation > cfg.constraint_tol
        ):
            for _ in range(4):
                eq_idx = [i for i, k in enumerate(cons_eval.kinds) if k == "eq"]
                viol_ineq = [
                    i
                    for i, (k, v) in enumerate(zip(cons_eval.kinds, cons_eval.values))
                    if k == "ineq" and v > cfg.constraint_tol * 0.1
                ]
                act_proj = eq_idx + sorted(working_ineq | set(viol_ineq))
                if not act_proj:
                    break
                J_p = merit_eval.jacobian
                C_p = cons_eval.jacobian
                col_scales_p = _compute_variable_scales(cur_lens, J_p, C_p, cfg.scale_floor)
                C_s = C_p[act_proj, :] * col_scales_p[None, :]
                c_a = cons_eval.values[act_proj]
                row_n = np.linalg.norm(C_s, axis=1)
                row_n = np.where(row_n > 1e-14, row_n, 1.0)
                U_p, s_p, Vt_p = np.linalg.svd(C_s / row_n[:, None], full_matrices=False)
                if s_p.size == 0 or s_p[0] <= 1e-14:
                    break
                r_p = int(np.sum(s_p > cfg.svd_rcond * s_p[0]))
                dx_s_proj = Vt_p[:r_p, :].T @ ((U_p[:, :r_p].T @ (-(c_a / row_n))) / s_p[:r_p])
                dx_proj = col_scales_p * dx_s_proj
                lens_p = cur_lens.with_variables(x + dx_proj)
                m_p, c_p = self._eval_state(lens_p, constraint_spec, with_grad=True)
                if m_p.valid_ray_ratio >= cfg.min_valid_ray_ratio and (
                    _constraint_l1_violation(c_p) < _constraint_l1_violation(cons_eval)
                ):
                    x = x + dx_proj
                    cur_lens = lens_p
                    merit_eval, cons_eval = m_p, c_p
                    if (
                        cons_eval.max_eq_violation <= cfg.constraint_tol * 0.1
                        and cons_eval.max_ineq_violation <= cfg.constraint_tol * 0.1
                    ):
                        break
                else:
                    break

        elapsed = time.perf_counter() - t_start
        return OptimizationResult(
            lens=cur_lens,
            x_final=x.copy(),
            initial_merit=initial_merit,
            final_merit=merit_eval.merit,
            initial_rms_spot_um=initial_rms,
            final_rms_spot_um=merit_eval.mean_rms_spot_um,
            rms_spot_um_by_field=list(merit_eval.rms_spot_um_by_field),
            max_eq_violation=cons_eval.max_eq_violation,
            max_ineq_violation=cons_eval.max_ineq_violation,
            converged=converged,
            stop_reason=stop_reason,
            cycles=len(history),
            elapsed_sec=elapsed,
            history=history,
        )
