# Documentation Changelog

모든 PRD, 개발 로드맵, 기술 논의 HTML 스냅샷의 버전 변경 이력을 통합 관리합니다.
버전 규칙은 [Semantic Versioning](https://semver.org/) (`vMAJOR.MINOR.PATCH`)과 **불변 아카이빙 원칙(기존 버전 파일 보존)**을 따릅니다.

---

## [v1.0.2] - 2026-12-27 (Phase 2 Completion: CODE V KKT-DLS & Global Escape)
### Added
- **Phase 2 CODE V 최적화기 재현 (`src/optimizer/`)**:
  - `codev_dls_repro.py`: SVD Range-Nullspace Exact Lagrange Multiplier KKT 풀이, Active-Set 부등식 제어, Adaptive Multiplicative Damping, IMP Step Optimization, Maratos 보정 및 Manifold Projection Polish
  - `global_escape.py`: Isshiki Gaussian Escape Function 기반 다중 Basin 전역 탐색기
  - `baselines.py`: 비교 벤치마크용 `Penalty-Adam`, `Penalty-L-BFGS-B`
  - `tests/test_kkt_dls.py` (6개 추가 → 누적 `pytest` 15/15 PASS) 및 `src/phase2_benchmark_demo.py`
### Verified
- Detuned Cooke Triplet (`N=12`): RMS `509.58 → 19.36 um` (Global Escape `14.74 um`), `eq = 7.94e-10`, `ineq = 0.00`
- Mobile 6P 10th-Order Even-Asphere (`N=54`): RMS `110.28 → 3.70 um` (Merit 1,399x 감소), `eq = 8.62e-11`, `ineq = 3.64e-13`

---

## [v1.0.1] - 2026-12-27 (Phase 1 Completion & Daily Sync Setup)
### Added
- **일자별 동기화 체계**: [AGENTS.md](../AGENTS.md), [docs/daily/2026-12-27.md](./daily/2026-12-27.md), [docs/daily/daily_2026-12-27.html](./daily/daily_2026-12-27.html)
- **Phase 1 미분 가능 광학 엔진 (`src/raytracer/`)**:
  - `autodiff.py` (`float64` Forward-Mode AD `DualArray`), `lens_system.py` (CODE V `.seq` I/O), `presets.py` (4종 벤치마크), `diff_raytracer.py` (IFT 비구면 교점 + 3D Snell + OPD), `merit_function.py` (TRA/OPD + 물리 제약 야코비안)
  - 검증 스위트 `tests/test_raytracer.py` (9/9 PASS) 및 `src/phase1_benchmark_demo.py`
### Changed
- `requirements.txt`에서 `pywin32`를 Windows 조건부로 분리해 모바일 Linux 클라우드 샌드박스 호환성 확보
- `docs/index.html`에 일자별 동기화 로그 섹션 추가

---

## [v1.0.0] - 2026-12-27
### Added
- **문서 허브 포털**: [docs/index.html](./index.html) 및 반응형 공용 스타일시트 [docs/assets/style.css](./assets/style.css) 구축
- **PRD `v1.0.0`**: [PRD_v1.0.0.md](./prd/PRD_v1.0.0.md), [PRD_v1.0.0.html](./prd/PRD_v1.0.0.html), [prd/VERSION_HISTORY.md](./prd/VERSION_HISTORY.md) 작성
  - CODE V COM 1-Cycle Probing 역공학, PyTorch `float64` 미분 광선추적기, KKT-DLS 재현, ML/DL 4대 개선 모듈, KPI 및 리스크 정의
- **개발 로드맵 `v1.0.0`**: [ROADMAP_v1.0.0.md](./roadmap/ROADMAP_v1.0.0.md), [ROADMAP_v1.0.0.html](./roadmap/ROADMAP_v1.0.0.html) 작성
  - Phase 0 ~ Phase 5 (12주 기준) 단계별 모듈 구조, 검증 게이트, PC-모바일 분업 전략 수립
- **논의 기록 `v1.0.0`**: [discussion_v1.0.0.html](./discussions/discussion_v1.0.0.html), [discussions/VERSION_HISTORY.md](./discussions/VERSION_HISTORY.md) 작성
  - 1차 킥오프 기술 논의(CODE V 역공학·재현·ML/DL·모바일 Antigravity 연속 작업 방법) HTML 아카이빙
