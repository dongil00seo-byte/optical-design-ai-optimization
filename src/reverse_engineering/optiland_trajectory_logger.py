"""Optiland 0.7.0 Native KKT-DLS & SciPy TRF Trajectory Logger (Cross-Platform).

Provides real open-source optical optimizer trajectories in the exact same
`TrajectoryDataset` JSON schema used for CODE V COM logs (`AUT; MXC 1; GO`),
enabling:
1. **License-free / Cross-Platform Reverse Engineering**: Runs on Windows PC,
   Linux, and cloud sandboxes with zero CODE V / COM dependency.
2. **White-Box vs. Black-Box Validation**: Captures Optiland 0.7.0's true
   internal `LevenbergController` / `KKTController` state (`lam`, `lam_kkt`,
   scaling `D`, Goldfarb-Idnani active set & multipliers, penalty `sigma`)
   alongside blind `(x_t, delta_x_t)` steps so `DampingIdentifier` can be
   verified directly against a real independent KKT-DLS implementation.
3. **Native Optiland Optic Interoperability**: Also supports running Optiland's
   own `CookeTriplet` ray tracer + `OptimizationProblem` + `minimize("dls")`.
4. **Multi-Solver Benchmarking**: Includes a `SciPyTRFLogger` (`scipy.optimize`
   Trust-Region Reflective) for head-to-head solver fingerprinting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import numpy as np
from scipy.optimize import least_squares

from src.raytracer import (
    ConstraintEvaluation,
    ConstraintSpec,
    LensSystem,
    MeritEvaluation,
    evaluate_constraints,
    evaluate_merit,
)
from .trajectory_schema import (
    TrajectoryDataset,
    TrajectoryStep,
    constraint_spec_to_dict,
)


def _configure_safe_cache_env() -> None:
    """Ensure Numba/Matplotlib caches point to writable temp directories.

    Prevents slow permission-retry stalls when importing `optiland` inside
    read-only site-packages or headless cloud sandboxes.
    """
    tmp_root = Path(tempfile.gettempdir())
    if not os.environ.get("NUMBA_CACHE_DIR"):
        numba_dir = tmp_root / "optical_ai_numba_cache"
        numba_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(numba_dir)
    if not os.environ.get("MPLCONFIGDIR"):
        mpl_dir = tmp_root / "optical_ai_mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    if not os.environ.get("MPLBACKEND"):
        os.environ["MPLBACKEND"] = "Agg"


def is_optiland_available() -> bool:
    """Return True if `optiland` (>= 0.7 with native DLS) is installed.

    Uses top-level `find_spec("optiland")` + filesystem check so it never
    triggers an eager `optiland` import (or Numba cache initialization) during
    pytest collection.
    """
    import importlib.util

    spec = importlib.util.find_spec("optiland")
    if spec is None or not spec.origin:
        return False
    pkg_dir = Path(spec.origin).parent
    return (pkg_dir / "optimization" / "native" / "least_squares.py").exists()


def _import_optiland_dls():
    """Lazily import Optiland 0.7+ native DLS internals after configuring caches."""
    _configure_safe_cache_env()
    from optiland.optimization.control.kkt import KKTController
    from optiland.optimization.control.levenberg import LevenbergController
    from optiland.optimization.native._dls_common import _Counter
    from optiland.optimization.native._dls_run import _DLSRun, _Settings
    from optiland.optimization.native.least_squares import (
        _assemble_result,
        _scaling_options,
        _starting_point,
    )

    return (
        KKTController,
        LevenbergController,
        _Counter,
        _DLSRun,
        _Settings,
        _assemble_result,
        _scaling_options,
        _starting_point,
    )


@dataclass
class OptilandDLSConfig:
    """Configuration for running Optiland 0.7.0's native KKT-DLS solver."""

    max_cycles: int = 25
    max_nfev: int | None = None
    x_scale: str | float | np.ndarray = "jac"  # "jac" (Moré), 1.0 (Additive), or custom array
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    jacobian_update: str = "exact"
    constraint_tol: float = 1e-6
    n_rings: int = 3
    n_arms: int = 6
    merit_mode: str = "tra"
    reference: str = "chief"


@dataclass
class SolverRunSummary:
    """Summary metrics for comparing open-source solvers on identical benchmarks."""

    solver_name: str
    lens_name: str
    n_variables: int
    cycles: int
    nfev: int
    elapsed_sec: float
    initial_merit: float
    final_merit: float
    initial_rms_spot_um: float
    final_rms_spot_um: float
    max_eq_violation: float
    max_ineq_violation: float
    stop_reason: str
    converged: bool
    x_final: np.ndarray = field(repr=False)


class OptilandLensEvaluator:
    """Optiland 0.7.0 `Evaluator` + `SupportsConstraints` adapter for `LensSystem`.

    Bridges our exact `float64` Forward-Mode AD raytracer into Optiland's native
    `dls` / `KKTController` engine with zero finite-difference noise and exact
    physical constraint Jacobians.
    """

    backend: str = "numpy"

    def __init__(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
        n_rings: int = 3,
        n_arms: int = 6,
        merit_mode: str = "tra",
        reference: str = "chief",
        constraint_tol: float = 1e-6,
        residual_weights: np.ndarray | None = None,
    ):
        self.base_lens = lens.clone()
        self.constraint_spec = constraint_spec
        self.n_rings = n_rings
        self.n_arms = n_arms
        self.merit_mode = merit_mode
        self.reference = reference
        self.constraint_tol = float(constraint_tol)

        self._x = self.base_lens.get_variable_vector().astype(np.float64, copy=True)
        self.n_vars = int(self._x.size)
        self.nfev = 0
        self.njev = 0

        # Optional per-residual non-negative weight multiplier sqrt(w_k)
        # so Optiland minimizes sum((sqrt(w_k) * f_k)^2) = f^T W f.
        self._sqrt_w: np.ndarray | None = (
            np.sqrt(np.asarray(residual_weights, dtype=np.float64))
            if residual_weights is not None
            else None
        )

        # Cache last evaluation at `x` to avoid redundant raytraces across
        # residuals() / constraints() / jacobian() / constraint_jacobian().
        self._cache_x: np.ndarray | None = None
        self._cache_with_grad: bool = False
        self._cache_merit: MeritEvaluation | None = None
        self._cache_cons: ConstraintEvaluation | None = None

        # Inspect constraint metadata at initial point
        init_m, init_c = self._eval_at(self._x, with_grad=False)
        self._n_residuals = int(init_m.residuals.size)
        if self._sqrt_w is not None and self._sqrt_w.size != self._n_residuals:
            raise ValueError(
                f"residual_weights length ({self._sqrt_w.size}) != n_residuals ({self._n_residuals})"
            )

        if init_c is not None and len(init_c.values) > 0:
            self.n_constraints = int(len(init_c.values))
            self._eq_mask = np.asarray([k == "eq" for k in init_c.kinds], dtype=bool)
            self._c_tols = np.full(self.n_constraints, self.constraint_tol, dtype=np.float64)
            self._c_labels = list(init_c.names)
        else:
            self.n_constraints = 0
            self._eq_mask = np.zeros(0, dtype=bool)
            self._c_tols = np.zeros(0, dtype=np.float64)
            self._c_labels = []

    def _eval_at(
        self, x: np.ndarray, with_grad: bool
    ) -> tuple[MeritEvaluation, ConstraintEvaluation | None]:
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if (
            self._cache_x is not None
            and np.array_equal(x_arr, self._cache_x)
            and (self._cache_with_grad or not with_grad)
            and self._cache_merit is not None
        ):
            return self._cache_merit, self._cache_cons

        lens_x = self.base_lens.with_variables(x_arr)
        m_eval = evaluate_merit(
            lens_x,
            n_rings=self.n_rings,
            n_arms=self.n_arms,
            mode=self.merit_mode,
            reference=self.reference,
            with_grad=with_grad,
        )
        c_eval = (
            evaluate_constraints(
                lens_x,
                self.constraint_spec,
                with_grad=with_grad,
                trace=m_eval.trace,
            )
            if self.constraint_spec is not None
            else None
        )
        if with_grad:
            self.njev += 1
        self.nfev += 1

        self._cache_x = x_arr.copy()
        self._cache_with_grad = with_grad
        self._cache_merit = m_eval
        self._cache_cons = c_eval
        return m_eval, c_eval

    # --- Optiland Evaluator protocol ---

    def read_x(self) -> np.ndarray:
        return self._x.copy()

    def write_x(self, x: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=np.float64).reshape(-1).copy()

    def residuals(self, x: np.ndarray) -> np.ndarray:
        m_eval, _ = self._eval_at(x, with_grad=False)
        if m_eval.valid_ray_ratio < 1.0:
            return np.full(self._n_residuals, np.nan, dtype=np.float64)
        r = m_eval.residuals.copy()
        if self._sqrt_w is not None:
            r = r * self._sqrt_w
        return r

    def value(self, x: np.ndarray) -> float:
        r = self.residuals(x)
        if not np.all(np.isfinite(r)):
            return float("inf")
        return float(r @ r)

    def jacobian(self, x: np.ndarray, r0: np.ndarray | None = None) -> np.ndarray:
        del r0
        m_eval, _ = self._eval_at(x, with_grad=True)
        J = m_eval.jacobian.copy()
        if self._sqrt_w is not None:
            J = J * self._sqrt_w[:, None]
        return J

    # --- Optiland SupportsConstraints protocol ---

    def constraint_rows(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        return self._eq_mask.copy(), self._c_tols.copy(), list(self._c_labels)

    def constraints(self, x: np.ndarray) -> np.ndarray:
        if self.n_constraints == 0:
            return np.zeros(0, dtype=np.float64)
        _, c_eval = self._eval_at(x, with_grad=False)
        return c_eval.values.copy()

    def constraint_jacobian(self, x: np.ndarray) -> np.ndarray:
        if self.n_constraints == 0:
            return np.zeros((0, self.n_vars), dtype=np.float64)
        _, c_eval = self._eval_at(x, with_grad=True)
        return c_eval.jacobian.copy()


class _WhiteBoxDLSObserver:
    """Optiland Observer capturing blind steps + exact internal controller state."""

    def __init__(
        self,
        controller: Any,
        max_cycles: int,
        base_lens: LensSystem,
        n_rings: int,
        n_arms: int,
    ):
        self.controller = controller
        self.max_cycles = int(max_cycles)
        self.base_lens = base_lens
        self.n_rings = n_rings
        self.n_arms = n_arms

        self.prev_x: np.ndarray | None = None
        self.prev_merit: float | None = None
        self.steps: list[TrajectoryStep] = []
        self.whitebox_records: list[dict[str, Any]] = []

    def on_start(self, state: Any) -> None:
        self.prev_x = np.asarray(state.x, dtype=np.float64).copy()
        self.prev_merit = 0.5 * float(state.value)

    def on_step(self, state: Any) -> None:
        assert self.prev_x is not None
        x_new = np.asarray(state.x, dtype=np.float64).copy()
        dx = x_new - self.prev_x
        merit_after = 0.5 * float(state.value)

        ctl = self.controller
        # Extract exact white-box internals from Optiland's controller BEFORE
        # _DLSRun._advance() updates J / rescales D for the next outer iteration.
        is_kkt = hasattr(ctl, "lam_kkt")
        d_vec = np.asarray(ctl.d, dtype=np.float64).copy() if ctl.d is not None else None
        if is_kkt:
            # When the unconstrained Levenberg step already satisfies all rows,
            # KKTController sets _mu=0 and uses ctl.lam; otherwise ctl.lam_kkt.
            has_kkt_active = bool(np.any(ctl._active)) and float(np.linalg.norm(ctl._mu)) > 0.0
            lam_used = float(ctl.lam_kkt if has_kkt_active else ctl.lam)
            diag = ctl.diagnostics(ctl._s[: ctl._n_hard])
            active_set = list(diag["active_set"])
            multipliers = {k: float(v) for k, v in diag["multipliers"].items()}
            sigma = float(ctl.sigma)
        else:
            lam_used = float(ctl.lam)
            active_set = []
            multipliers = {}
            sigma = 0.0

        self.steps.append(
            TrajectoryStep(
                cycle=int(state.iteration),
                x=self.prev_x.tolist(),
                delta_x=dx.tolist(),
                merit_before=float(self.prev_merit) if self.prev_merit is not None else None,
                merit_after=merit_after,
                active_constraints_reported=active_set,
            )
        )
        self.whitebox_records.append(
            {
                "cycle": int(state.iteration),
                "true_lambda": lam_used,
                "true_d": d_vec.tolist() if d_vec is not None else None,
                "true_radius_after": float(ctl.radius) if ctl.radius is not None else None,
                "true_active_set": active_set,
                "true_multipliers_optiland": multipliers,
                "true_sigma": sigma,
                "on_boundary": bool(getattr(ctl, "on_boundary", False)),
            }
        )

        self.prev_x = x_new
        self.prev_merit = merit_after

        if int(state.iteration) >= self.max_cycles:
            raise StopIteration

    def on_end(self, state: Any, result: Any) -> None:
        del state, result


class OptilandDLSLogger:
    """Runs Optiland 0.7.0's native KKT-DLS solver and exports a `TrajectoryDataset`."""

    def __init__(self, config: OptilandDLSConfig | None = None):
        self.config = config or OptilandDLSConfig()

    def record_trajectory(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
        residual_weights: np.ndarray | None = None,
        weight_group_labels: list[str] | None = None,
        true_group_merit_weights: dict[str, float] | None = None,
    ) -> tuple[TrajectoryDataset, SolverRunSummary]:
        """Execute Optiland's real native DLS core and log blind + white-box data."""
        (
            KKTController,
            LevenbergController,
            _Counter,
            _DLSRun,
            _Settings,
            _assemble_result,
            _scaling_options,
            _starting_point,
        ) = _import_optiland_dls()

        cfg = self.config
        t0 = time.perf_counter()

        cur_lens = lens.clone()
        initial_seq = cur_lens.to_seq_string()
        meta = cur_lens.variable_metadata()
        x0 = cur_lens.get_variable_vector()

        # Baseline evaluation (unweighted physical metrics for consistent comparison)
        m_init = evaluate_merit(cur_lens, n_rings=cfg.n_rings, n_arms=cfg.n_arms, with_grad=False)

        evaluator = OptilandLensEvaluator(
            cur_lens,
            constraint_spec=constraint_spec,
            n_rings=cfg.n_rings,
            n_arms=cfg.n_arms,
            merit_mode=cfg.merit_mode,
            reference=cfg.reference,
            constraint_tol=cfg.constraint_tol,
            residual_weights=residual_weights,
        )

        n = evaluator.n_vars
        lower = np.full(n, -np.inf, dtype=np.float64)
        upper = np.full(n, np.inf, dtype=np.float64)
        max_nfev = cfg.max_nfev if cfg.max_nfev is not None else max(400, 12 * cfg.max_cycles * max(n, 1))

        counter = _Counter(evaluator)
        scaling_opts = _scaling_options(cfg.x_scale, n)
        if counter.n_constraints > 0:
            controller = KKTController(*counter.constraint_rows(), lower, upper, **scaling_opts)
        else:
            controller = LevenbergController(**scaling_opts)

        observer = _WhiteBoxDLSObserver(
            controller=controller,
            max_cycles=cfg.max_cycles,
            base_lens=cur_lens,
            n_rings=cfg.n_rings,
            n_arms=cfg.n_arms,
        )

        start = _starting_point(evaluator, counter, x0.copy())
        settings = _Settings(
            lower=lower,
            upper=upper,
            max_nfev=max_nfev,
            ftol=cfg.ftol,
            xtol=cfg.xtol,
            gtol=cfg.gtol,
            jacobian_update=cfg.jacobian_update,
            observers=[observer],
            criterion=None,
        )
        run = _DLSRun(counter, controller, settings, start)
        run.run()
        evaluator.write_x(run.x)
        result = _assemble_result(run)
        elapsed = time.perf_counter() - t0

        # Final physical metrics on unweighted lens
        final_lens = cur_lens.with_variables(np.asarray(result.x, dtype=np.float64))
        m_final = evaluate_merit(final_lens, n_rings=cfg.n_rings, n_arms=cfg.n_arms, with_grad=False)
        c_final = (
            evaluate_constraints(final_lens, constraint_spec, with_grad=False, trace=m_final.trace)
            if constraint_spec is not None
            else None
        )

        if isinstance(cfg.x_scale, str) and cfg.x_scale == "jac":
            damping_mode = "multiplicative_more"
            source_tag = "optiland_dls_jac"
        elif np.isscalar(cfg.x_scale):
            damping_mode = "additive"
            source_tag = "optiland_dls_additive"
        else:
            damping_mode = "fixed_custom"
            source_tag = "optiland_dls_custom"

        metadata: dict[str, Any] = {
            "n_rings": cfg.n_rings,
            "n_arms": cfg.n_arms,
            "optiland_damping_mode": damping_mode,
            "optiland_whitebox": {
                "damping_mode": damping_mode,
                "x_scale_spec": (
                    cfg.x_scale
                    if isinstance(cfg.x_scale, (str, float, int))
                    else np.asarray(cfg.x_scale, dtype=float).tolist()
                ),
                "controller_type": type(controller).__name__,
                "steps": observer.whitebox_records,
            },
        }
        if weight_group_labels is not None:
            metadata["weight_group_labels"] = list(weight_group_labels)
        if true_group_merit_weights is not None:
            metadata["optiland_whitebox"]["true_group_merit_weights"] = dict(true_group_merit_weights)

        dataset = TrajectoryDataset(
            lens_name=cur_lens.name,
            source=source_tag,
            initial_seq=initial_seq,
            variable_names=[m.name for m in meta],
            variable_kinds=[m.kind for m in meta],
            constraint_spec=constraint_spec_to_dict(constraint_spec),
            steps=observer.steps,
            metadata=metadata,
        )

        summary = SolverRunSummary(
            solver_name=f"Optiland DLS ({damping_mode})",
            lens_name=cur_lens.name,
            n_variables=n,
            cycles=len(observer.steps),
            nfev=int(result.nfev),
            elapsed_sec=elapsed,
            initial_merit=float(m_init.merit),
            final_merit=float(m_final.merit),
            initial_rms_spot_um=float(m_init.mean_rms_spot_um),
            final_rms_spot_um=float(m_final.mean_rms_spot_um),
            max_eq_violation=float(c_final.max_eq_violation) if c_final is not None else 0.0,
            max_ineq_violation=float(c_final.max_ineq_violation) if c_final is not None else 0.0,
            stop_reason=str(result.stop_reason or result.message),
            converged=bool(result.success) or len(observer.steps) >= cfg.max_cycles,
            x_final=np.asarray(result.x, dtype=np.float64),
        )
        return dataset, summary


def run_optiland_native_optic_cooke(
    perturb_scale: float = 1.08,
    max_nfev: int = 180,
) -> dict[str, Any]:
    """Run Optiland's OWN raytracer (`CookeTriplet`) + `minimize(..., method='dls')`.

    Demonstrates full cross-engine interoperability with Optiland's native
    `Optic`, `OptimizationProblem`, `DefaultMeritBlock`, and hard `f2` EFL
    constraint.
    """
    _configure_safe_cache_env()
    from optiland.optimization import HistoryObserver, OptimizationProblem, minimize
    from optiland.samples.objectives import CookeTriplet

    t0 = time.perf_counter()
    lens = CookeTriplet()
    # Perturb front/rear radii so DLS performs genuine multi-cycle optimization
    lens.surfaces[1].geometry.radius *= perturb_scale
    lens.surfaces[6].geometry.radius *= (2.0 - perturb_scale)

    problem = OptimizationProblem()
    for surf_idx in range(1, 7):
        problem.add_variable(lens, "radius", surface_number=surf_idx)
        problem.add_variable(lens, "thickness", surface_number=surf_idx, min_val=0.5)

    # Hard EFL equality constraint at 50 mm + RMS spot merit across all 3 fields
    problem.add_constraint(
        operand_type="f2",
        target=50.0,
        input_data={"optic": lens},
    )
    for hy in (0.0, 0.7, 1.0):
        problem.add_operand(
            operand_type="rms_spot_size",
            target=0.0,
            weight=1.0,
            input_data={
                "optic": lens,
                "surface_number": -1,
                "Hx": 0.0,
                "Hy": hy,
                "num_rays": 5,
                "wavelength": "all",
                "distribution": "hexapolar",
            },
        )

    initial_merit = float(problem.sum_squared())
    initial_efl = float(lens.paraxial.f2())
    hist = HistoryObserver()
    res = minimize(
        problem,
        method="dls",
        maxiter=max_nfev,
        tol=1e-6,
        observers=[hist],
    )
    elapsed = time.perf_counter() - t0
    final_efl = float(lens.paraxial.f2())

    return {
        "lens": "Optiland Native CookeTriplet",
        "n_variables": len(problem.variables),
        "initial_merit": initial_merit,
        "final_merit": float(res.fun),
        "initial_efl_mm": initial_efl,
        "final_efl_mm": final_efl,
        "efl_error_mm": abs(final_efl - 50.0),
        "iterations": int(res.nit),
        "nfev": int(res.nfev),
        "elapsed_sec": elapsed,
        "active_set": list(getattr(res, "active_set", []) or []),
        "max_constraint_violation": float(getattr(res, "max_constraint_violation", 0.0) or 0.0),
        "stop_reason": str(getattr(res, "stop_reason", res.message)),
        "history_len": len(hist.records),
    }


@dataclass
class SciPyTRFConfig:
    """Configuration for SciPy Trust-Region Reflective (`least_squares`) baseline."""

    max_nfev: int = 80
    x_scale: str | float = "jac"  # "jac" (multiplicative) or 1.0 (additive)
    rho_eq: float = 10.0
    rho_ineq: float = 10.0
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    n_rings: int = 3
    n_arms: int = 6


class SciPyTRFLogger:
    """Runs `scipy.optimize.least_squares(method='trf')` and logs accepted steps."""

    def __init__(self, config: SciPyTRFConfig | None = None):
        self.config = config or SciPyTRFConfig()

    def record_trajectory(
        self,
        lens: LensSystem,
        constraint_spec: ConstraintSpec | None = None,
    ) -> tuple[TrajectoryDataset, SolverRunSummary]:
        cfg = self.config
        t0 = time.perf_counter()

        cur_lens = lens.clone()
        initial_seq = cur_lens.to_seq_string()
        meta = cur_lens.variable_metadata()
        x0 = cur_lens.get_variable_vector().astype(np.float64)

        m_init = evaluate_merit(cur_lens, n_rings=cfg.n_rings, n_arms=cfg.n_arms, with_grad=False)
        n_res_merit = int(m_init.residuals.size)

        # Track accepted outer-iteration points (whenever `jac(x)` is invoked
        # by SciPy TRF, `x` is a newly accepted iterate!).
        accepted_xs: list[np.ndarray] = []
        accepted_merits: list[float] = []

        cache: dict[str, Any] = {"x": None, "m": None, "c": None, "with_grad": False}

        def _eval(x: np.ndarray, with_grad: bool):
            x_arr = np.asarray(x, dtype=np.float64)
            if (
                cache["x"] is not None
                and np.array_equal(x_arr, cache["x"])
                and (cache["with_grad"] or not with_grad)
            ):
                return cache["m"], cache["c"]
            lx = cur_lens.with_variables(x_arr)
            m_ev = evaluate_merit(lx, n_rings=cfg.n_rings, n_arms=cfg.n_arms, with_grad=with_grad)
            c_ev = (
                evaluate_constraints(lx, constraint_spec, with_grad=with_grad, trace=m_ev.trace)
                if constraint_spec is not None
                else None
            )
            cache.update(x=x_arr.copy(), m=m_ev, c=c_ev, with_grad=with_grad)
            return m_ev, c_ev

        def _residuals(x: np.ndarray) -> np.ndarray:
            m_ev, c_ev = _eval(x, with_grad=False)
            if m_ev.valid_ray_ratio < 1.0:
                extra = len(c_ev.values) if c_ev is not None else 0
                return np.full(n_res_merit + extra, 1e6, dtype=np.float64)
            blocks = [m_ev.residuals]
            if c_ev is not None and len(c_ev.values) > 0:
                w_c = np.array(
                    [
                        cfg.rho_eq if k == "eq" else (cfg.rho_ineq if v > 0.0 else 0.0)
                        for k, v in zip(c_ev.kinds, c_ev.values)
                    ],
                    dtype=np.float64,
                )
                blocks.append(w_c * c_ev.values)
            return np.concatenate(blocks)

        def _jacobian(x: np.ndarray) -> np.ndarray:
            m_ev, c_ev = _eval(x, with_grad=True)
            # SciPy TRF calls `jac` once at x0 and then once at each accepted iterate.
            x_copy = np.asarray(x, dtype=np.float64).copy()
            if not accepted_xs or float(np.linalg.norm(x_copy - accepted_xs[-1])) > 1e-15:
                accepted_xs.append(x_copy)
                accepted_merits.append(float(m_ev.merit))

            blocks = [m_ev.jacobian]
            if c_ev is not None and len(c_ev.values) > 0:
                w_c = np.array(
                    [
                        cfg.rho_eq if k == "eq" else (cfg.rho_ineq if v > 0.0 else 0.0)
                        for k, v in zip(c_ev.kinds, c_ev.values)
                    ],
                    dtype=np.float64,
                )
                blocks.append(w_c[:, None] * c_ev.jacobian)
            return np.vstack(blocks)

        res = least_squares(
            _residuals,
            x0,
            jac=_jacobian,
            method="trf",
            x_scale=cfg.x_scale,
            ftol=cfg.ftol,
            xtol=cfg.xtol,
            gtol=cfg.gtol,
            max_nfev=cfg.max_nfev,
        )
        elapsed = time.perf_counter() - t0

        # Ensure final accepted point is recorded if distinct from last jac() call
        x_fin = np.asarray(res.x, dtype=np.float64)
        final_lens = cur_lens.with_variables(x_fin)
        m_final = evaluate_merit(final_lens, n_rings=cfg.n_rings, n_arms=cfg.n_arms, with_grad=False)
        c_final = (
            evaluate_constraints(final_lens, constraint_spec, with_grad=False, trace=m_final.trace)
            if constraint_spec is not None
            else None
        )
        if not accepted_xs or float(np.linalg.norm(x_fin - accepted_xs[-1])) > 1e-14:
            accepted_xs.append(x_fin.copy())
            accepted_merits.append(float(m_final.merit))

        steps: list[TrajectoryStep] = []
        for idx in range(len(accepted_xs) - 1):
            dx = accepted_xs[idx + 1] - accepted_xs[idx]
            if float(np.linalg.norm(dx)) < 1e-14:
                continue
            steps.append(
                TrajectoryStep(
                    cycle=idx + 1,
                    x=accepted_xs[idx].tolist(),
                    delta_x=dx.tolist(),
                    merit_before=accepted_merits[idx],
                    merit_after=accepted_merits[idx + 1],
                )
            )

        mode_tag = "jac" if cfg.x_scale == "jac" else "additive"
        dataset = TrajectoryDataset(
            lens_name=cur_lens.name,
            source=f"scipy_trf_{mode_tag}",
            initial_seq=initial_seq,
            variable_names=[m.name for m in meta],
            variable_kinds=[m.kind for m in meta],
            constraint_spec=constraint_spec_to_dict(constraint_spec),
            steps=steps,
            metadata={
                "n_rings": cfg.n_rings,
                "n_arms": cfg.n_arms,
                "scipy_x_scale": cfg.x_scale,
                "rho_eq": cfg.rho_eq,
                "rho_ineq": cfg.rho_ineq,
            },
        )

        summary = SolverRunSummary(
            solver_name=f"SciPy TRF (x_scale={cfg.x_scale})",
            lens_name=cur_lens.name,
            n_variables=int(x0.size),
            cycles=len(steps),
            nfev=int(res.nfev),
            elapsed_sec=elapsed,
            initial_merit=float(m_init.merit),
            final_merit=float(m_final.merit),
            initial_rms_spot_um=float(m_init.mean_rms_spot_um),
            final_rms_spot_um=float(m_final.mean_rms_spot_um),
            max_eq_violation=float(c_final.max_eq_violation) if c_final is not None else 0.0,
            max_ineq_violation=float(c_final.max_ineq_violation) if c_final is not None else 0.0,
            stop_reason=str(res.message),
            converged=bool(res.success),
            x_final=x_fin,
        )
        return dataset, summary
