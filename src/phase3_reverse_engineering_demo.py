"""Phase 3 Reverse Engineering & System Identification Benchmark Demo.

1. Generates 3 standardized controlled black-box trajectory datasets in
   `data/trajectories/` (Regime A: Equality-only Cooke Triplet,
   Regime B: Active-Set inequality collision Cooke Triplet,
   Regime C: 54-var Mobile 6P 10th-order even-asphere multi-scale damping).
2. Runs `DampingIdentifier` blindly (never reading hidden ground truth) to
   recover effective lambda_t, step-halving alpha_t, active constraints, and
   variable-group damping weight ratios.
3. Saves structured JSON reports to `data/reports/` and prints PRD Gate metrics
   (target: step-direction cosine similarity >= 0.95).
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from src.reverse_engineering import (
    DampingIdentifier,
    TrajectoryDataset,
    generate_reference_trajectories,
)


def run_phase3_demo():
    print("=" * 96)
    print("Phase 3: CODE V Reverse Engineering & System Identification Suite")
    print("=" * 96)

    t0 = time.perf_counter()
    traj_paths = generate_reference_trajectories("data/trajectories")
    print(f"Generated {len(traj_paths)} reference trajectories in {time.perf_counter() - t0:.2f}s:")
    for key, path in traj_paths.items():
        print(f"  - {key:<18s}: {path}")
    print()

    identifier = DampingIdentifier(n_rings=3, n_arms=6)
    report_dir = Path("data/reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    for key, path in traj_paths.items():
        ds = TrajectoryDataset.load_json(path)
        t1 = time.perf_counter()
        rep = identifier.identify(ds, identify_group_weights=True)
        elapsed = time.perf_counter() - t1

        rep_path = rep.save_json(report_dir / f"id_report_{key}.json")

        # Post-hoc comparison against hidden oracle ground truth (if present)
        gt = ds.metadata.get("oracle_ground_truth", {})
        gt_weights = gt.get("config", {}).get("group_damping_weights", {})
        gt_lams = gt.get("true_lambdas", [])
        gt_active = gt.get("true_active_sets", [])

        print("-" * 96)
        print(f"Regime: {key} | Lens: {rep.lens_name} (N={rep.n_variables}, steps={rep.n_steps_analyzed}, time={elapsed:.2f}s)")
        print("-" * 96)
        print(f"  Cosine Sim (Scaled) : mean={rep.mean_cosine_scaled:.6f}, median={rep.median_cosine_scaled:.6f}, min={rep.min_cosine_scaled:.6f}  (PRD Gate >= 0.95)")
        print(f"  Cosine Sim (Raw)    : mean={rep.mean_cosine_raw:.6f}")
        print(f"  Mean Rel Step Err   : {rep.group_scaling.before_mean_rel_error:.4e} (uniform) -> {rep.group_scaling.after_mean_rel_error:.4e} (identified weights)")
        print(f"  Step-Halving Cycles : {rep.step_halving_cycles} / {rep.n_steps_analyzed}")
        if rep.estimated_accel_lambda_ratio is not None:
            print(f"  Empirical Accel Law : median(lam_{{t+1}}/lam_t) = {rep.estimated_accel_lambda_ratio:.3f}")

        # Group weights comparison
        w_est = rep.group_scaling.weights_by_group
        w_line = ", ".join(
            f"{g}: {val:.2f}" + (f" (true={gt_weights[g]:.2f})" if g in gt_weights else "")
            for g, val in w_est.items()
        )
        print(f"  Group Weights       : {w_line}")

        if gt_lams:
            est_lams = [s.lambda_hat for s in rep.steps]
            med_lam_err = float(np.median([abs(e - t) / t for e, t in zip(est_lams, gt_lams)]))
            print(f"  Lambda Recovery Err : median rel err = {med_lam_err * 100:.2f}%")
        if gt_active:
            match_cnt = sum(
                1 for s, ga in zip(rep.steps, gt_active) if set(s.inferred_active_constraints) == set(ga)
            )
            print(f"  Active-Set Match    : {match_cnt} / {len(rep.steps)} ({100.0 * match_cnt / len(rep.steps):.1f}%)")
        print(f"  Report Saved        : {rep_path}")
        print()


if __name__ == "__main__":
    run_phase3_demo()
