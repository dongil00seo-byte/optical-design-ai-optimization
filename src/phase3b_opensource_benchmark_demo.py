"""Phase 3B Open-Source Reverse Engineering & Multi-Solver Benchmark Demo (v1.2.0).

Executes three reproducible cross-platform experiments without CODE V COM:
1. **Optiland 0.7.0 White-Box vs. Black-Box Validation**:
   - Optiland Native KKT-DLS (`x_scale=1.0` Additive vs. `x_scale="jac"` Moré Multiplicative)
   - Automatic damping-type classification (`additive` vs. `multiplicative` vs. `group_multiplicative`)
   - Active-set & per-step `lambda_t` correlation against Optiland's real internal `KKTController`
   - Native Optiland `CookeTriplet` (`optiland.optimization.minimize(..., method="dls")`) check
2. **Inverse Merit Function Weight Recovery (KKT-Projected NNLS)**:
   - Blind recovery of hidden Field Weights (`WTF = 1 : 3 : 6`) and Wavelength Weights (`WTW = 4 : 1 : 1.5`)
     directly from observed Optiland DLS trajectories
3. **Head-to-Head Multi-Solver Benchmark & Optimizer Fingerprinting**:
   - `CODE V KKT-DLS` vs. `Optiland DLS (jac)` vs. `Optiland DLS (additive)` vs. `SciPy TRF (jac)`
   - Tested on Detuned Cooke Triplet (`N = 12`) and Mobile 6P 10th-Order Even-Asphere (`N = 54`)
   - Saves trajectories to `data/trajectories/` and report JSON to `data/reports/opensource_benchmark_v1.2.0.json`.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from src.raytracer import (
    ConstraintSpec,
    make_cooke_triplet,
    make_mobile_6p_asphere,
)
from src.optimizer import CodeVDLSOptimizer, DLSConfig
from src.reverse_engineering import (
    DampingIdentifier,
    OptilandDLSConfig,
    OptilandDLSLogger,
    SciPyTRFConfig,
    SciPyTRFLogger,
    TrajectoryDataset,
    TrajectoryStep,
    build_residual_group_masks,
    compare_with_whitebox,
    constraint_spec_to_dict,
    expand_group_weights_to_residuals,
    run_optiland_native_optic_cooke,
)


def _detuned_cooke():
    lens = make_cooke_triplet()
    x = lens.get_variable_vector()
    factors = np.array(
        [1.10, 0.95, 0.90, 1.05, 1.08, 0.95, 0.92, 1.05, 1.12, 0.96, 0.91, 1.04],
        dtype=np.float64,
    )
    return lens.with_variables(x * factors)


def _kkt_dls_to_dataset(lens, spec: ConstraintSpec, res, n_rings: int, n_arms: int) -> TrajectoryDataset:
    meta = lens.variable_metadata()
    steps: list[TrajectoryStep] = []
    for log in res.history:
        if float(np.linalg.norm(log.delta_x)) < 1e-14:
            continue
        steps.append(
            TrajectoryStep(
                cycle=log.cycle,
                x=log.x.tolist(),
                delta_x=log.delta_x.tolist(),
                merit_before=float(log.merit),
                active_constraints_reported=list(log.active_constraints),
            )
        )
    return TrajectoryDataset(
        lens_name=lens.name,
        source="codev_kkt_dls_repro",
        initial_seq=lens.to_seq_string(),
        variable_names=[m.name for m in meta],
        variable_kinds=[m.kind for m in meta],
        constraint_spec=constraint_spec_to_dict(spec),
        steps=steps,
        metadata={"n_rings": n_rings, "n_arms": n_arms},
    )


def run_benchmark() -> dict:
    t_start = time.perf_counter()
    traj_dir = Path("data/trajectories")
    report_dir = Path("data/reports")
    traj_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cooke_lens = _detuned_cooke()
    cooke_spec = ConstraintSpec(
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
    mobile_lens = make_mobile_6p_asphere()
    mobile_spec = ConstraintSpec(
        efl_target=4.5,
        ttl_max=6.0,
        bfl_min=0.5,
        ct_min_glass=0.25,
        ct_max_glass=1.2,
        ct_min_air=0.08,
        et_min_glass=0.15,
        et_min_air=0.05,
        max_cra_deg=35.0,
    )

    ident_fast = DampingIdentifier(n_rings=2, n_arms=4)
    ident_std = DampingIdentifier(n_rings=3, n_arms=6)
    output: dict = {"experiments": {}}

    # =========================================================================
    # Experiment 1: Optiland 0.7.0 White-Box vs. Black-Box Validation
    # =========================================================================
    print("=" * 100)
    print("Experiment 1: Optiland 0.7.0 White-Box vs. Black-Box Reverse Engineering Validation")
    print("=" * 100)
    # 1A/1B: EFL-constrained Cooke Triplet (trust-region damping genuinely active: lam ~ 1e-5..1e-3)
    eq_spec = ConstraintSpec(efl_target=50.0)
    wb_active_spec = ConstraintSpec(efl_target=50.0, ttl_max=65.0, ct_min_glass=0.8, et_min_glass=0.4)

    ds_add, sum_add = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=14, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(cooke_lens, eq_spec)
    ds_add.save_json(traj_dir / "cooke_optiland_dls_additive.json")
    rep_add = ident_fast.identify(ds_add, identify_group_weights=True, classify_damping_type=True)
    wb_add = compare_with_whitebox(rep_add, ds_add)

    ds_jac, sum_jac = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=14, x_scale="jac", n_rings=2, n_arms=4)
    ).record_trajectory(cooke_lens, eq_spec)
    ds_jac.save_json(traj_dir / "cooke_optiland_dls_jac.json")
    rep_jac = ident_fast.identify(ds_jac, identify_group_weights=True, classify_damping_type=True)
    wb_jac = compare_with_whitebox(rep_jac, ds_jac)

    # 1C: Active-Set inequality collision validation (EFL + TTL + CT + ET)
    ds_act, _ = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=14, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(cooke_lens, wb_active_spec)
    rep_act = ident_fast.identify(ds_act, identify_group_weights=False, classify_damping_type=True)
    wb_act = compare_with_whitebox(rep_act, ds_act)

    native_cooke = run_optiland_native_optic_cooke(perturb_scale=1.08, max_nfev=150)

    for label, rep, wb in [
        ("Optiland DLS (x_scale=1.0, Additive, EFL_eq)", rep_add, wb_add),
        ("Optiland DLS (x_scale='jac', Moré, EFL_eq)", rep_jac, wb_jac),
        ("Optiland DLS (Active-Set 4 Constraints)", rep_act, wb_act),
    ]:
        ds_info = rep.damping_structure
        print(f"  [{label}]")
        print(
            f"    Detected Type : {ds_info.detected_type} (true={wb.true_damping_mode}, match={wb.damping_mode_matched}, "
            f"margin={ds_info.confidence_margin * 100:.1f}%)"
        )
        print(
            f"    Rel Errors    : additive={ds_info.additive_mean_rel_error:.4e}, "
            f"multiplicative={ds_info.multiplicative_mean_rel_error:.4e}, "
            f"group_mul={ds_info.group_multiplicative_mean_rel_error:.4e}"
        )
        print(
            f"    White-Box Val : step_cosine={wb.mean_step_cosine:.6f}, "
            f"active_match={100 * (wb.active_set_match_rate or 0):.1f}%, "
            f"log10(lam)_corr={wb.lambda_log10_correlation}, "
            f"lam_med_err={None if wb.lambda_median_rel_error is None else round(wb.lambda_median_rel_error * 100, 2)}%"
        )
    print(
        f"  [Optiland Native Optic CookeTriplet] EFL: {native_cooke['initial_efl_mm']:.3f} -> "
        f"{native_cooke['final_efl_mm']:.6f} mm (err={native_cooke['efl_error_mm']:.2e}), "
        f"Merit: {native_cooke['initial_merit']:.4e} -> {native_cooke['final_merit']:.4e}, "
        f"Active: {native_cooke['active_set']}"
    )
    print()

    output["experiments"]["whitebox_validation"] = {
        "optiland_additive": {
            "damping_structure": asdict(rep_add.damping_structure),
            "whitebox": asdict(wb_add),
        },
        "optiland_multiplicative": {
            "damping_structure": asdict(rep_jac.damping_structure),
            "whitebox": asdict(wb_jac),
        },
        "optiland_active_set": {
            "damping_structure": asdict(rep_act.damping_structure),
            "whitebox": asdict(wb_act),
        },
        "optiland_native_optic": native_cooke,
    }

    # =========================================================================
    # Experiment 2: Inverse Merit Function Weight Recovery (WTF & WTW)
    # =========================================================================
    print("=" * 100)
    print("Experiment 2: Inverse Merit Function Weight Recovery (KKT Nullspace-Projected NNLS)")
    print("=" * 100)
    # 2A: Hidden Field Weights (WTF = 1 : 3 : 6) under Optiland Multiplicative DLS
    f_names, f_masks = build_residual_group_masks(cooke_lens, n_rings=2, n_arms=4, group_by="field")
    true_wtf = {f_names[0]: 1.0, f_names[1]: 3.0, f_names[2]: 6.0}
    res_w_wtf = expand_group_weights_to_residuals(true_wtf, f_names, f_masks)
    ds_wtf, _ = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=14, x_scale="jac", n_rings=2, n_arms=4)
    ).record_trajectory(
        cooke_lens,
        ConstraintSpec(efl_target=50.0),
        residual_weights=res_w_wtf,
        true_group_merit_weights=true_wtf,
    )
    ds_wtf.save_json(traj_dir / "cooke_optiland_hidden_wtf.json")
    rep_wtf = ident_fast.identify(
        ds_wtf,
        identify_group_weights=False,
        classify_damping_type=True,
        recover_merit_weights_by="field",
    )
    wb_wtf = compare_with_whitebox(rep_wtf, ds_wtf)
    mw_wtf = rep_wtf.merit_weight_recovery

    # 2B: Hidden Wavelength Weights (WTW = 4 : 1 : 1.5) under Optiland Additive DLS
    w_names, w_masks = build_residual_group_masks(cooke_lens, n_rings=2, n_arms=4, group_by="wavelength")
    true_wtw = {w_names[0]: 4.0, w_names[1]: 1.0, w_names[2]: 1.5}
    res_w_wtw = expand_group_weights_to_residuals(true_wtw, w_names, w_masks)
    ds_wtw, _ = OptilandDLSLogger(
        OptilandDLSConfig(max_cycles=14, x_scale=1.0, n_rings=2, n_arms=4)
    ).record_trajectory(
        cooke_lens,
        ConstraintSpec(efl_target=50.0),
        residual_weights=res_w_wtw,
        true_group_merit_weights=true_wtw,
    )
    ds_wtw.save_json(traj_dir / "cooke_optiland_hidden_wtw.json")
    rep_wtw = ident_fast.identify(
        ds_wtw,
        identify_group_weights=False,
        classify_damping_type=True,
        recover_merit_weights_by="wavelength",
    )
    wb_wtw = compare_with_whitebox(rep_wtw, ds_wtw)
    mw_wtw = rep_wtw.merit_weight_recovery

    def _norm_dict(d: dict[str, float]) -> dict[str, float]:
        arr = np.array(list(d.values()), dtype=np.float64)
        mean_v = float(np.mean(arr))
        return {k: round(float(v) / mean_v, 4) for k, v in d.items()}

    print(f"  [2A: Hidden Field Weights WTF (Optiland jac)]")
    print(f"    True (norm)      : {_norm_dict(true_wtf)}")
    print(f"    Recovered (NNLS) : { {k: round(v, 4) for k, v in mw_wtf.weights_by_group.items()} }")
    print(
        f"    Step Error       : {mw_wtf.before_mean_rel_error:.4e} -> {mw_wtf.after_mean_rel_error:.4e} | "
        f"Cosine: {mw_wtf.before_mean_cosine:.5f} -> {mw_wtf.after_mean_cosine:.5f} | "
        f"Max Weight Rel Err: {100 * (wb_wtf.merit_weight_max_rel_error or 0):.2f}%"
    )
    print(f"  [2B: Hidden Wavelength Weights WTW (Optiland additive)]")
    print(f"    True (norm)      : {_norm_dict(true_wtw)}")
    print(f"    Recovered (NNLS) : { {k: round(v, 4) for k, v in mw_wtw.weights_by_group.items()} }")
    print(
        f"    Step Error       : {mw_wtw.before_mean_rel_error:.4e} -> {mw_wtw.after_mean_rel_error:.4e} | "
        f"Cosine: {mw_wtw.before_mean_cosine:.5f} -> {mw_wtw.after_mean_cosine:.5f} | "
        f"Max Weight Rel Err: {100 * (wb_wtw.merit_weight_max_rel_error or 0):.2f}%"
    )
    print()

    output["experiments"]["inverse_merit_weights"] = {
        "field_wtf": {
            "true_normalized": _norm_dict(true_wtf),
            "recovery": asdict(mw_wtf),
            "whitebox": asdict(wb_wtf),
        },
        "wavelength_wtw": {
            "true_normalized": _norm_dict(true_wtw),
            "recovery": asdict(mw_wtw),
            "whitebox": asdict(wb_wtw),
        },
    }

    # =========================================================================
    # Experiment 3: Head-to-Head Multi-Solver Benchmark & Fingerprinting
    # =========================================================================
    print("=" * 100)
    print("Experiment 3: Multi-Solver Benchmark (CODE V KKT-DLS vs. Optiland DLS vs. SciPy TRF)")
    print("=" * 100)

    benchmarks_out: dict[str, list[dict]] = {}
    cases = [
        (
            "cooke_triplet_12v",
            "Detuned Cooke Triplet 50mm f/4 (N=12)",
            cooke_lens,
            cooke_spec,
            DLSConfig(max_cycles=35, lambda_init=1e-2, n_rings=3, n_arms=6),
            35,
            80,
        ),
        (
            "mobile_6p_54v",
            "Mobile 6P 10th-Order Even-Asphere F/2.0 (N=54)",
            mobile_lens,
            mobile_spec,
            DLSConfig(max_cycles=35, lambda_init=1e-1, max_scaled_step=2.0, n_rings=3, n_arms=6),
            35,
            80,
        ),
    ]

    for key, title, lens_obj, spec_obj, dls_cfg, opt_cycles, trf_nfev in cases:
        print("-" * 100)
        print(f"Benchmark: {title}")
        print("-" * 100)
        print(
            f"  {'Solver':<28s} | {'Steps':>5s} | {'Time':>6s} | {'FinalMerit':>10s} | "
            f"{'Mean RMS':>9s} | {'Eq Viol':>9s} | {'Ineq Viol':>9s} | {'ID Type / Cos':>22s}"
        )
        print("-" * 100)

        rows: list[dict] = []

        # 1) CODE V KKT-DLS (Our Phase 2 reproduction)
        res_ours = CodeVDLSOptimizer(dls_cfg).optimize(lens_obj, spec_obj)
        ds_ours = _kkt_dls_to_dataset(lens_obj, spec_obj, res_ours, dls_cfg.n_rings, dls_cfg.n_arms)
        # Fingerprint first 10 steps for speed on 54-var lens
        ds_ours_sub = TrajectoryDataset(
            lens_name=ds_ours.lens_name,
            source=ds_ours.source,
            initial_seq=ds_ours.initial_seq,
            variable_names=ds_ours.variable_names,
            variable_kinds=ds_ours.variable_kinds,
            constraint_spec=ds_ours.constraint_spec,
            steps=ds_ours.steps[:10],
            metadata=ds_ours.metadata,
        )
        fp_ours = ident_std.identify(ds_ours_sub, identify_group_weights=False, classify_damping_type=True)
        row_ours = {
            "solver": "CODE V KKT-DLS (Ours)",
            "steps": res_ours.cycles,
            "elapsed_sec": round(res_ours.elapsed_sec, 3),
            "initial_merit": res_ours.initial_merit,
            "final_merit": res_ours.final_merit,
            "initial_rms_um": res_ours.initial_rms_spot_um,
            "final_rms_um": res_ours.final_rms_spot_um,
            "max_eq_violation": res_ours.max_eq_violation,
            "max_ineq_violation": res_ours.max_ineq_violation,
            "id_damping_type": fp_ours.damping_structure.detected_type,
            "id_cosine": fp_ours.mean_cosine_scaled,
        }
        rows.append(row_ours)

        # 2) Optiland Native KKT-DLS (x_scale="jac", Moré Multiplicative)
        ds_oj, sum_oj = OptilandDLSLogger(
            OptilandDLSConfig(max_cycles=opt_cycles, x_scale="jac", n_rings=3, n_arms=6)
        ).record_trajectory(lens_obj, spec_obj)
        ds_oj.save_json(traj_dir / f"{key}_optiland_jac.json")
        ds_oj_sub = TrajectoryDataset(
            lens_name=ds_oj.lens_name,
            source=ds_oj.source,
            initial_seq=ds_oj.initial_seq,
            variable_names=ds_oj.variable_names,
            variable_kinds=ds_oj.variable_kinds,
            constraint_spec=ds_oj.constraint_spec,
            steps=ds_oj.steps[:10],
            metadata=ds_oj.metadata,
        )
        fp_oj = ident_std.identify(ds_oj_sub, identify_group_weights=False, classify_damping_type=True)
        row_oj = {
            "solver": "Optiland DLS (x_scale=jac)",
            "steps": sum_oj.cycles,
            "elapsed_sec": round(sum_oj.elapsed_sec, 3),
            "initial_merit": sum_oj.initial_merit,
            "final_merit": sum_oj.final_merit,
            "initial_rms_um": sum_oj.initial_rms_spot_um,
            "final_rms_um": sum_oj.final_rms_spot_um,
            "max_eq_violation": sum_oj.max_eq_violation,
            "max_ineq_violation": sum_oj.max_ineq_violation,
            "id_damping_type": fp_oj.damping_structure.detected_type,
            "id_cosine": fp_oj.mean_cosine_scaled,
        }
        rows.append(row_oj)

        # 3) Optiland Native KKT-DLS (x_scale=1.0, Additive)
        ds_oa, sum_oa = OptilandDLSLogger(
            OptilandDLSConfig(max_cycles=opt_cycles, x_scale=1.0, n_rings=3, n_arms=6)
        ).record_trajectory(lens_obj, spec_obj)
        ds_oa_sub = TrajectoryDataset(
            lens_name=ds_oa.lens_name,
            source=ds_oa.source,
            initial_seq=ds_oa.initial_seq,
            variable_names=ds_oa.variable_names,
            variable_kinds=ds_oa.variable_kinds,
            constraint_spec=ds_oa.constraint_spec,
            steps=ds_oa.steps[:10],
            metadata=ds_oa.metadata,
        )
        fp_oa = ident_std.identify(ds_oa_sub, identify_group_weights=False, classify_damping_type=True)
        row_oa = {
            "solver": "Optiland DLS (x_scale=1.0)",
            "steps": sum_oa.cycles,
            "elapsed_sec": round(sum_oa.elapsed_sec, 3),
            "initial_merit": sum_oa.initial_merit,
            "final_merit": sum_oa.final_merit,
            "initial_rms_um": sum_oa.initial_rms_spot_um,
            "final_rms_um": sum_oa.final_rms_spot_um,
            "max_eq_violation": sum_oa.max_eq_violation,
            "max_ineq_violation": sum_oa.max_ineq_violation,
            "id_damping_type": fp_oa.damping_structure.detected_type,
            "id_cosine": fp_oa.mean_cosine_scaled,
        }
        rows.append(row_oa)

        # 4) SciPy TRF (x_scale="jac", Penalty Constraints)
        ds_trf, sum_trf = SciPyTRFLogger(
            SciPyTRFConfig(max_nfev=trf_nfev, x_scale="jac", rho_eq=20.0, rho_ineq=20.0, n_rings=3, n_arms=6)
        ).record_trajectory(lens_obj, spec_obj)
        ds_trf.save_json(traj_dir / f"{key}_scipy_trf.json")
        ds_trf_sub = TrajectoryDataset(
            lens_name=ds_trf.lens_name,
            source=ds_trf.source,
            initial_seq=ds_trf.initial_seq,
            variable_names=ds_trf.variable_names,
            variable_kinds=ds_trf.variable_kinds,
            constraint_spec=ds_trf.constraint_spec,
            steps=ds_trf.steps[:10],
            metadata=ds_trf.metadata,
        )
        fp_trf = ident_std.identify(ds_trf_sub, identify_group_weights=False, classify_damping_type=True)
        row_trf = {
            "solver": "SciPy TRF (x_scale=jac)",
            "steps": sum_trf.cycles,
            "elapsed_sec": round(sum_trf.elapsed_sec, 3),
            "initial_merit": sum_trf.initial_merit,
            "final_merit": sum_trf.final_merit,
            "initial_rms_um": sum_trf.initial_rms_spot_um,
            "final_rms_um": sum_trf.final_rms_spot_um,
            "max_eq_violation": sum_trf.max_eq_violation,
            "max_ineq_violation": sum_trf.max_ineq_violation,
            "id_damping_type": fp_trf.damping_structure.detected_type,
            "id_cosine": fp_trf.mean_cosine_scaled,
        }
        rows.append(row_trf)

        for r in rows:
            print(
                f"  {r['solver']:<28s} | {r['steps']:>5d} | {r['elapsed_sec']:>5.2f}s | "
                f"{r['final_merit']:>10.3e} | {r['final_rms_um']:>6.2f} um | "
                f"{r['max_eq_violation']:>9.2e} | {r['max_ineq_violation']:>9.2e} | "
                f"{r['id_damping_type']:<14s} {r['id_cosine']:.4f}"
            )
        print()
        benchmarks_out[key] = rows

    output["experiments"]["multi_solver_benchmarks"] = benchmarks_out
    output["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    out_path = report_dir / "opensource_benchmark_v1.2.0.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved full benchmark report to: {out_path} (total {output['total_elapsed_sec']:.2f}s)")
    return output


if __name__ == "__main__":
    run_benchmark()
