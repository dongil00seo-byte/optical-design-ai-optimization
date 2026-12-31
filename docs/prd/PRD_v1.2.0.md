# Product Requirements Document (PRD)
## CODE V 최적화 알고리즘 역공학 및 AI/ML 기반 광학 최적화 엔진 개발

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | **`v1.2.0`** (Phase 4 AI/ML 최적화 엔진 구현 및 검증 결과 반영) |
| **이전 버전** | [PRD_v1.1.0.md](./PRD_v1.1.0.md) · [PRD_v1.0.0.md](./PRD_v1.0.0.md) (보존됨) |
| **작성일** | 2026-12-31 |
| **프로젝트 저장소** | `dongil00seo-byte/optical-design-ai-optimization` |
| **HTML 리포트** | [PRD_v1.2.0.html](./PRD_v1.2.0.html) |
| **버전 이력** | [VERSION_HISTORY.md](./VERSION_HISTORY.md) |
| **연관 로드맵** | [ROADMAP_v1.0.0.md](../roadmap/ROADMAP_v1.0.0.md) |

---

## v1.1.0 → v1.2.0 주요 개정 내역 (Delta Summary)

1. **Track A — L2O Neural Damping & Low-Rank Preconditioner 구현 및 KPI 초과 달성**:
   - 순수 NumPy/SciPy `float64` 기반 스케일 불변 특징 추출기(`extract_l2o_features`) + 2-브랜치 MLP(`L2ODampingNetwork`) + 신경망 게이트 저랭크(Low-Rank) 2차 잔차 곡률 Preconditioner + SVD Range-Nullspace KKT 풀이(`L2ODLSOptimizer`)를 구현.
   - Stage 1(Phase 3 궤적 모방 학습) + Stage 2(Unrolled 다단계 미세조정) 2단계 파이프라인 확립.
   - **Mobile 6P 10차 비구면(`N=54`) 벤치마크 실측**:
     - 동일 35사이클 기준 Merit **`7.507e-06 → 4.136e-06`** (RMS **`3.70 μm → 2.83 μm`**), 등식 제약 오차 `2.01e-09`.
     - 목표 Merit 도달 사이클 단축: `5e-5` 기준 **61.5% 단축**(13→5), `2e-5` 기준 **66.7% 단축**(18→6), `7.6e-6` 기준 **34.3% 단축**(35→23) — **PRD Gate($\ge 30\%$) 통과**.
2. **Track B — 조건부 생성형 초기 구조 제안기(CVAE) + 제약 다양체 투영 구현**:
   - 무차원 광학 스케일링 법칙 + `float64` 조건부 VAE(`ConditionalLensGenerator`) + SVD 최소 노름 제약 투영(`project_to_feasible_manifold`)을 결합.
   - 미학습 목표 스펙(`EFL=60mm, F/4, HFOV=18°`) 벤치마크에서 무작위 초기화 대비 **33.4배 낮은 Merit (`1.499e-04` vs `5.011e-03`) / 5.78배 작은 RMS Spot (`16.78 μm` vs `96.99 μm`)** 달성(유효 광선율 100%, `eq=1.49e-11`).
3. **Track C — Differentiable FFT PSF/MTF & 멀티피직스 Surrogate 구현**:
   - Phase 1의 `opd_waves`와 정확한 역전파 FFT Adjoint + $F/\#$ 컷오프 주파수 미분을 결합한 `DifferentiableFFTMTF` 구현 — 이상적 무수차 Strehl `1.000000`, 유한차분 대비 그래디언트 상대 오차 **`6.135e-07`**.
   - RSoft/LightTools 연동용 Multi-Scale RBF + Linear `MultiphysicsSurrogate` 구현 — 해석적 야코비안 오차 **`5.98e-09`**.
   - Track B → Track A → Track C를 통합한 `HybridOpticalPipeline` 구축 완료 (`pytest` 누적 **28/28 PASS**).

---

## 1. 제품 목표 및 검증 현황 (Phase 0 ~ Phase 4 완료 기준)

| 단계 | 핵심 산출물 | PRD KPI 기준 | 실측 달성 수치 (`v1.2.0`) | 상태 |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 1** | `src/raytracer/` (`DualArray` + IFT + `.seq` I/O) | 야코비안 상대 오차 $< 10^{-8}$ | Cooke `6.16e-10` / 6P `1.30e-09` (9.05x↑) | **PASS** |
| **Phase 2** | `src/optimizer/` (SVD KKT-DLS + Isshiki Escape) | 제약 오차 $< 10^{-5}$, 베이스라인 우위 | 6P `3.70 μm` (`eq=8.6e-11`, L-BFGS 대비 74x↑) | **PASS** |
| **Phase 3** | `src/reverse_engineering/` (COM 로거 + System ID) | 스텝 코사인 유사도 $\ge 0.95$ | Regime A `1.0000` / B `0.9994` / C `0.9975` | **PASS** |
| **Phase 4** | `src/ml_optimizer/` (L2O · CVAE · FFT MTF · Hybrid) | 6P 사이클 $\ge 30\%$ 단축, 생성형 우위 | **6P `2.83 μm`, 사이클 34.3~66.7%↓, CVAE 33.4x↑, MTF grad `6.1e-7`** | **PASS** |
| **Phase 5** | 최종 CODE V / LightTools 교차 검증 & 리포트 | `.seq` 내보내기 교차 검증, 최종 벤치마크 | 다음 착수 대상 | **NEXT** |

---

## 2. Phase 5 (최종 교차 검증 및 배포) 착수 스펙

1. **Windows CODE V 실측 궤적 수집 & L2O 재학습**:
   - `codev_trajectory_logger.py`로 실제 CODE V `AUT; MXC 1; GO` 궤적을 수집하여 `L2ODampingNetwork.train_stage1_imitation()`에 투입하고 실제 상용 엔진 대비 수렴 가속비를 비교 검증한다.
2. **`.seq` 내보내기 기반 CODE V / LightTools 교차 검증**:
   - `HybridOpticalPipeline`이 산출한 최적 처방(`.seq`)을 CODE V 및 LightTools에서 열어 MTF, PSF, Distortion, Ghost/Stray Light 수치를 교차 검증한다.
3. **종합 벤치마크 리포트(`docs/reports/benchmark_v1.0.0.html`) 및 `PRD_v2.0.0` 발행**:
   - 자유곡면(Freeform/XY Polynomial), 편광, 공차 민감도(As-Built MTF) 최적화 확장안을 정의한다.
