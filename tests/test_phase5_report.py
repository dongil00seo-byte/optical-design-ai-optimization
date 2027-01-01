"""Phase 5 Deliverables Verification: Benchmark HTML Report, .seq Exports & PRD v2.0.0."""

from __future__ import annotations

import json
from pathlib import Path

from src.raytracer import LensSystem, compute_paraxial


ROOT = Path(__file__).resolve().parents[1]


def test_phase5_exported_seq_files_roundtrip():
    exports = [
        (ROOT / "data/exports/mobile_6p_kkt_dls.seq", 12, 4.5),
        (ROOT / "data/exports/mobile_6p_l2o_dls.seq", 12, 4.5),
        (ROOT / "data/exports/cooke_60mm_hybrid_ai.seq", 6, 60.0),
    ]
    for path, expected_surfaces, expected_efl in exports:
        assert path.exists(), f"Missing exported .seq file: {path}"
        lens = LensSystem.from_seq_file(path)
        assert len(lens.surfaces) == expected_surfaces
        parax = compute_paraxial(lens, with_grad=False)
        assert abs(float(parax.efl) - expected_efl) < 1e-3


def test_phase5_benchmark_html_and_prd_v2_integrity():
    report_html = ROOT / "docs/reports/benchmark_v1.0.0.html"
    report_json = ROOT / "data/reports/benchmark_v1.0.0_data.json"
    prd_v2_md = ROOT / "docs/prd/PRD_v2.0.0.md"
    prd_v2_html = ROOT / "docs/prd/PRD_v2.0.0.html"

    assert report_html.exists()
    assert report_json.exists()
    assert prd_v2_md.exists()
    assert prd_v2_html.exists()

    html_text = report_html.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "L2O-DLS" in html_text
    assert "mobile_6p_l2o_dls.seq" in html_text

    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["mobile_6p"]["l2o_dls"]["merit"] < data["mobile_6p"]["kkt_dls"]["merit"]
    assert data["mobile_6p"]["l2o_dls"]["cycle_reduction_76e6_pct"] >= 30.0
    assert data["cooke_60mm_unseen_spec"]["merit_gain_vs_random_x"] > 10.0

    # Ensure immutable preservation of previous PRD versions
    for prev in ("PRD_v1.0.0.md", "PRD_v1.1.0.md", "PRD_v1.2.0.md"):
        assert (ROOT / "docs/prd" / prev).exists()
