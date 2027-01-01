# Documentation Changelog

모든 PRD, 개발 로드맵, 기술 논의 HTML 스냅샷의 버전 변경 이력을 통합 관리합니다.
버전 규칙은 [Semantic Versioning](https://semver.org/) (`vMAJOR.MINOR.PATCH`)과 **불변 아카이빙 원칙(기존 버전 파일 보존)**을 따릅니다.

---

## [v2.1.0] - 2027-01-01 (Phase 3B: Open-Source Optiland DLS Reverse Engineering & Multi-Solver Benchmark)
### Added
- **오픈소스 실물 DLS 타깃 어댑터 (`src/reverse_engineering/optiland_trajectory_logger.py`)**:
  - `OptilandLensEvaluator`: 자체 `float64` Forward-Mode AD 광선추적기를 Optiland 0.7.0 `Evaluator` + `SupportsConstraints` 프로토콜로 브리지
  - `OptilandDLSLogger`: Optiland 0.7.0 네이티브 `LevenbergController` / Goldfarb-Idnani `KKTController` 실행 및 화이트박스 내부 상태 동시 로깅 + Optiland 자체 `CookeTriplet` (`minimize("dls")`) 상호운용성 검증
  - `SciPyTRFLogger`: 크로스 플랫폼 `scipy.optimize.least_squares(method="trf")` 궤적 로거
- **역최적화기 고도화 (`src/reverse_engineering/damping_identifier.py`)**:
  - `DampingStructureResult`: `additive` vs. `multiplicative` vs. `group_multiplicative` 감쇠 구조 자동 판별
  - `MeritWeightRecoveryResult`: KKT 영공간 투영 + 대칭 단체-제약(`sum(w)=G`) NNLS 기반 미지 Merit 가중치(`WTF` / `WTW`) 역추정
  - `compare_with_whitebox`: 블라인드 추정치 vs. Optiland 내부 실제 상태 1:1 대조 검증기
- **벤치마크 · 테스트 · 불변 `v2.1.0` 문서**:
  - `src/phase3b_opensource_benchmark_demo.py`, `tests/test_opensource_reverse_engineering.py` (+6개 → 누적 `pytest` 36/36 PASS), `data/reports/opensource_benchmark_v1.2.0.json`
  - [PRD_v2.1.0.md](./prd/PRD_v2.1.0.md), [PRD_v2.1.0.html](./prd/PRD_v2.1.0.html), [discussion_v1.2.0.html](./discussions/discussion_v1.2.0.html) (기존 `v1.0.0`~`v2.0.0` 보존)
### Verified
- Optiland 화이트박스 검증: Additive 판별 마진 **98.4%** (코사인 **`0.9999`**, Active-Set **100%**, $\lambda$ 오차 **0.08%**), Multiplicative 판별 마진 **64.7%** (코사인 **`0.9693`**), 4-제약 Active-Set **92.9%**
- 미지 Merit 가중치 복원: 숨겨진 필드 `WTF = 1:3:6` 최대 상대 오차 **`5.19%`** (코사인 `0.320 → 0.982`), 파장 `WTW = 4:1:1.5` 최대 상대 오차 **`12.38%`**
- Mobile 6P(54변수) 다중 솔버: Optiland Moré DLS **`0.84 μm`** vs. SciPy TRF `1.67 μm` vs. L2O-DLS `2.83 μm` vs. CODE V KKT-DLS `3.70 μm` vs. Optiland Additive `7.88 μm`

---

## [v2.0.0] - 2027-01-01 (Phase 5 Final Benchmark Report & Next-Gen PRD v2.0.0)
### Added
- **종합 벤치마크 HTML 리포트 & CODE V `.seq` 교차 검증 산출물**:
  - [docs/reports/benchmark_v1.0.0.html](./reports/benchmark_v1.0.0.html): Phase 1–4 전 구간 실측 성능, Mobile 6P 수렴 곡선 SVG, 다파장 FFT MTF vs 회절한계 SVG, Phase 3 역공학 변수군 가중치 SVG 및 CODE V `.seq` 원클릭 복사 뷰어 포함
  - `src/phase5_report_builder.py` 및 raw 데이터 스냅샷 `data/reports/benchmark_v1.0.0_data.json`
  - 상용 CODE V / LightTools 교차 검증용 `.seq` 3종 내보내기 (`data/exports/mobile_6p_l2o_dls.seq`, `mobile_6p_kkt_dls.seq`, `cooke_60mm_hybrid_ai.seq`)
  - `tests/test_phase5_report.py` (2개 추가 → 누적 `pytest` 30/30 PASS)
- **차세대 `PRD_v2.0.0` 발행** (기존 `v1.0.0`, `v1.1.0`, `v1.2.0` 불변 보존):
  - [PRD_v2.0.0.md](./prd/PRD_v2.0.0.md), [PRD_v2.0.0.html](./prd/PRD_v2.0.0.html): 자유곡면(XY Poly/Zernike/Forbes Q), 편광·다층 박막 3D $P$-Matrix & Vector PSF/MTF, 공차 민감도·Active Alignment 보상기·As-Built MTF 동시 최적화, 상용 SW Closed-Loop 교차 검증 및 Phase 6–9 로드맵 정의
- **일자별 동기화 로그**: [docs/daily/2027-01-01.md](./daily/2027-01-01.md), [docs/daily/daily_2027-01-01.html](./daily/daily_2027-01-01.html)

---

## [v1.2.0] - 2026-12-31 (Phase 4 Completion: AI/ML-Enhanced Optical Optimization)
### Added
- **Phase 4 AI/ML 광학 최적화 엔진 (`src/ml_optimizer/`)**:
  - `l2o_damping_net.py` (**Track A**): 스케일 불변 특징 추출기, `float64` L2O Neural Damping MLP, 저랭크 2차 잔차 곡률 Preconditioner, Stage 1(모방 학습)/Stage 2(Unrolled 미세조정) 및 `L2ODLSOptimizer`
  - `starting_point_gen.py` (**Track B**): 무차원 광학 스케일링, `float64` 조건부 VAE(`ConditionalLensGenerator`), SVD 물리 제약 다양체 투영(`project_to_feasible_manifold`)
  - `surrogate_mtf.py` (**Track C**): Phase 1 `opd_waves` 기반 역전파 FFT PSF/MTF 엔진(`DifferentiableFFTMTF`) 및 RSoft/LightTools용 Multi-Scale RBF+Linear `MultiphysicsSurrogate`
  - `hybrid_pipeline.py`: Track B → Track A → Track C Nullspace MTF/Multiphysics Polish 통합 파이프라인(`HybridOpticalPipeline`)
  - `tests/test_ml_optimizer.py` (7개 추가 → 누적 `pytest` 28/28 PASS), `src/phase4_ml_benchmark_demo.py`, `data/reports/phase4_ml_benchmark.json`
- **불변 버전 문서 `v1.2.0` 및 일일 동기화 로그 발행**:
  - [PRD_v1.2.0.md](./prd/PRD_v1.2.0.md), [PRD_v1.2.0.html](./prd/PRD_v1.2.0.html) (기존 `v1.0.0`, `v1.1.0` 보존)
  - [docs/daily/2026-12-31.md](./daily/2026-12-31.md), [docs/daily/daily_2026-12-31.html](./daily/daily_2026-12-31.html)
### Verified
- Track A (Mobile 6P `N=54`): 35사이클 Merit `7.507e-06 → 4.136e-06` (RMS `3.70 → 2.83 μm`), 목표 Merit 도달 사이클 **34.3% ~ 66.7% 단축** (PRD Gate ≥ 30% PASS)
- Track B (미학습 `EFL=60mm, F/4, HFOV=18°`): CVAE + 투영 + KKT-DLS `merit=1.499e-04` (`16.78 μm`) vs 무작위 `5.011e-03` (`96.99 μm`) — **33.4배 우위**
- Track C: `DifferentiableFFTMTF` Adjoint 그래디언트 오차 **`6.135e-07`**, `MultiphysicsSurrogate` 야코비안 오차 **`5.98e-09`**

---

## [v1.1.0] - 2026-12-27 (Phase 3 Completion: Reverse Engineering & System ID)
### Added
- **Phase 3 CODE V 역공학 & System ID (`src/reverse_engineering/`)**:
  - `trajectory_schema.py`: CODE V COM·합성 오라클 공용 JSON 궤적 스키마
  - `codev_trajectory_logger.py`: Windows CODE V COM 1-Cycle(`AUT; MXC 1; GO`) 프로버 (lazy `win32com` 격리)
  - `synthetic_oracle.py`: 숨겨진 변수군 가중치·적응형 감쇠·Active-Set 규칙 검증 오라클 + 3종 표준 궤적 데이터셋(`data/trajectories/*.json`)
  - `damping_identifier.py`: 역최적화 기반 $(\hat{\lambda}_t, \hat{\alpha}_t, \hat{D}_{\text{group}}, \hat{\mathcal{A}}_t)$ 식별기 및 경험적 가속 법칙 분석
  - `tests/test_reverse_engineering.py` (6개 추가 → 누적 `pytest` 21/21 PASS) 및 `src/phase3_reverse_engineering_demo.py`
  - 분석 리포트 아카이브 `data/reports/id_report_*.json`
- **불변 버전 문서 `v1.1.0` 발행**:
  - [PRD_v1.1.0.md](./prd/PRD_v1.1.0.md), [PRD_v1.1.0.html](./prd/PRD_v1.1.0.html), [discussion_v1.1.0.html](./discussions/discussion_v1.1.0.html) (기존 `v1.0.0` 보존)
### Verified
- Regime A (Cooke 등식): 코사인 유사도 **`1.000000`**, `w_thickness = 2.00` (true `2.00`), λ 중앙 오차 `0.00%`
- Regime B (Cooke Active-Set): 코사인 유사도 **`0.999395`**, `w_thickness = 2.50` (true `2.50`), λ 중앙 오차 `0.00%`
- Regime C (Mobile 6P 54변수): 코사인 유사도 **`0.997498`**, 4개 변수군 가중치 `1.00 / 2.50 / 4.00 / 9.00` 정확 복원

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
