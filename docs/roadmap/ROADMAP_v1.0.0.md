# 전체 개발 로드맵 (Development Roadmap)
## CODE V 최적화 역공학 → KKT-DLS 재현 → ML/DL 광학 최적화 고도화

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | `v1.0.0` |
| **작성일** | 2026-12-27 |
| **기반 PRD** | [PRD_v1.0.0.md](../prd/PRD_v1.0.0.md) |
| **HTML 뷰** | [ROADMAP_v1.0.0.html](./ROADMAP_v1.0.0.html) |

---

## 1. 전체 마일스톤 개요

```mermaid
flowchart LR
    P0["Phase 0<br/>기반·문서·버전 체계"] --> P1["Phase 1<br/>PyTorch float64<br/>미분 광선추적기"]
    P1 --> P2["Phase 2<br/>CODE V 스타일<br/>KKT-DLS 재현"]
    P2 --> P3["Phase 3<br/>COM 궤적 역공학<br/>& System ID"]
    P3 --> P4["Phase 4<br/>ML/DL 성능 개선<br/>(L2O · 생성형 · Surrogate)"]
    P4 --> P5["Phase 5<br/>CODE V 교차 검증<br/>& 최종 벤치마크"]
```

---

## 2. Phase별 상세 개발 계획

### Phase 0. 기반 인프라 및 버전 이력 관리 체계 (완료)
- **목표**: GitHub 기반 PC-모바일 하이브리드 개발 환경과 불변 버전 문서 아카이빙 체계 구축
- **산출물**:
  - `docs/index.html`, `docs/CHANGELOG.md`, `docs/assets/style.css`
  - `docs/prd/PRD_v1.0.0.{md,html}`, `docs/roadmap/ROADMAP_v1.0.0.{md,html}`, `docs/discussions/discussion_v1.0.0.html`
- **완료 기준**: 로컬 브라우저 및 모바일(GitHub/Remote Agents)에서 모든 문서·버전 링크 정상 동작.

### Phase 1. 미분 가능 광학 엔진 (Differentiable Optical Engine) — 1~2주차
- **목표**: CODE V 없이도 독립 실행되는 `torch.float64` 기반 고정밀 순차 광선추적기 및 Merit/제약 계산 엔진 구축
- **구현 모듈**:
  1. `src/raytracer/seq_parser.py`: CODE V `.seq` 포맷 파서/저장기 + 내장 벤치마크 프리셋(Singlet, Doublet, Cooke Triplet, 6P Mobile Lens)
  2. `src/raytracer/diff_raytracer.py`:
     - 구면(Spherical) 및 짝수 비구면(Even Asphere: $k, A_4, A_6, \dots, A_{16}$) Ray-Surface 교점(Damped Newton)
     - 3D Vector Snell's Law 굴절 + TIR(전반사) 안전 가드
     - `torch.func.jacrev` 기반 정확한 해석적 야코비안 $J, C$ 산출
  3. `src/raytracer/merit_function.py`:
     - 가중 TRA(Transverse Ray Aberration) RMS Spot Size, Wavefront OPD
     - 물리 제약 벡터: EFL, TTL, 중심 두께(CT), 가장자리 두께(ET), Distortion, CRA
- **검증 기준**:
  - 유한차분(Finite Difference) vs. `jacrev` 야코비안 상대 오차 $< 10^{-8}$
  - 표준 Cooke Triplet의 근축 EFL 및 상면 교점이 이론값/CODE V 대비 $< 10^{-6}\text{ mm}$ 일치

### Phase 2. CODE V 스타일 KKT-DLS 최적화기 재현 — 3~4주차
- **목표**: [dls_vs_adam_demo.py](../../src/dls_vs_adam_demo.py)의 단순 2D LM을 실제 광학 설계 수준의 Constrained KKT-DLS 및 Global Escape 탐색기로 고도화
- **구현 모듈**:
  1. `src/optimizer/codev_dls_repro.py`:
     - **KKT 블록 선형 시스템 풀이** (Exact Lagrange Multipliers, SVD/QR 안정화)
     - **Active-Set 부등식 제약 엔진** ($\mu_i$ 부호 기반 제약 활성화/해제)
     - **Adaptive Multiplicative Damping** ($D = \text{diag}(J^T J) + \epsilon I$) + 변수 스케일 정규화
     - **Step Optimization (IMP 모사)**: 다중 $\lambda$ 후보 및 Backtracking Line Search
  2. `src/optimizer/global_escape.py`:
     - Escape Function(Isshiki 방식) 기반 국소 최적해 탈출 및 다중 해(Multi-Solution) 풀 생성
- **검증 기준**:
  - Cooke Triplet 및 6P 렌즈에서 모든 물리 제약(EFL, CT/ET, TTL)을 오차 $< 10^{-5}$ 이내로 유지하며 RMS Spot 수렴
  - 기존 Penalty-only Adam/L-BFGS 대비 수렴 사이클 수 및 제약 정밀도 비교 리포트 생성

### Phase 3. CODE V 역공학(Reverse Engineering) & System ID — 5~6주차
- **목표**: 로컬 Windows PC의 CODE V COM API로 실제 최적화 궤적을 수집하고 내부 Damping/Scaling/Step 규칙을 정량 식별
- **구현 모듈**:
  1. `src/reverse_engineering/codev_trajectory_logger.py`:
     - `AUT; MXC 1; GO` 루프를 통한 사이클별 상태 $(\mathbf{x}_t, \Phi_t, \mathbf{c}_t, \Delta\mathbf{x}_t^{\text{CV}})$ JSON/CSV 자동 덤프
     - 4종 벤치마크 × 다양한 제약 시나리오(등식 고정, ET 경계 충돌, 고차 비구면 활성) 데이터셋 `data/trajectories/` 생성 및 GitHub 공유
  2. `src/reverse_engineering/damping_identifier.py`:
     - 역최적화(Inverse Optimization)로 $\lambda_t, D_t, \alpha_t$ 추정
     - CODE V 실제 스텝 $\Delta\mathbf{x}_t^{\text{CV}}$ vs. 재현 KKT-DLS 예측 스텝의 코사인 유사도·노름 오차 정량 분석
- **검증 기준**:
  - 역추정 모델의 스텝 방향 코사인 유사도 $\ge 0.95$
  - 역공학 분석 결과 반영 후 `PRD_v1.1.0` 및 `discussion_v1.1.0.html` 업데이트

### Phase 4. ML/DL 기반 성능 개선 (AI-Enhanced Optimizer) — 7~10주차
- **목표**: 역공학으로 파악한 CODE V DLS의 구조적 한계를 ML/DL로 돌파
- **구현 모듈**:
  1. `src/ml_optimizer/l2o_damping_net.py` (**Track A — 수렴 가속**):
     - 입력: $J^T J$ 특이값/조건수 특징, 변수별 gradient norm, 과거 스텝 예측-실제 감소율 $\rho_t$
     - 출력: 변수별 적응형 Damping 벡터 $\boldsymbol{\lambda}_t$ 및 저랭크(Low-rank) 비대각 Preconditioner
     - 학습: Phase 3 CODE V 궤적 모방 학습(Warm-start) → Unrolled Differentiable Optimization 미세조정
  2. `src/ml_optimizer/starting_point_gen.py` (**Track B — 전역 초기 구조 생성**):
     - 조건부 생성 모델(CVAE 또는 Diffusion)로 목표 스펙(FOV, F/#, TTL)에 맞는 다수의 초기 렌즈 처방 생성
     - 생성 직후 물리 제약 투영 + Phase 2 KKT-DLS 정밀 수렴 결합
  3. `src/ml_optimizer/surrogate_mtf.py` (**Track C — MTF / 멀티피직스 통합**):
     - FFT 기반 미분 가능 PSF/MTF 손실 함수 + RSoft/LightTools 시뮬레이션 결과 Neural Surrogate 결합
  4. `src/ml_optimizer/hybrid_pipeline.py`: Track A + B + C 통합 End-to-End 파이프라인
- **검증 기준**:
  - 6P 비구면 렌즈 기준 L2O-DLS가 표준 KKT-DLS 대비 목표 Merit 도달 사이클 수 $\ge 30\%$ 단축
  - 생성형 초기 구조 + KKT-DLS 조합이 무작위 초기화 대비 동일 시간 내 더 낮은 전역 Merit 달성

### Phase 5. 최종 교차 검증, 리포팅 및 배포 — 11~12주차
- **목표**: AI 최적화 결과를 `.seq`로 내보내 실제 CODE V / LightTools에서 최종 광학 성능(MTF, PSF, Distortion, Stray Light) 교차 검증
- **산출물**:
  - 종합 벤치마크 HTML 리포트 (`docs/reports/benchmark_v1.0.0.html`)
  - `PRD_v2.0.0` (자유곡면·편광·공차 민감도 최적화 확장안)

---

## 3. PC ↔ 모바일 Antigravity 분업 실행 전략

| 작업 구분 | 실행 환경 | 활용 대상 Phase |
| :--- | :--- | :--- |
| **CODE V COM 궤적 수집 & 최종 교차 검증** | Windows PC (또는 모바일 **Remote Control**) | Phase 3 데이터 추출, Phase 5 CODE V 검증 |
| **PyTorch 광학 엔진 · KKT-DLS · ML 모델 개발** | 모바일 **Remote Agents** (GitHub 클라우드 샌드박스) & PC 병행 | Phase 1, Phase 2, Phase 3 분석, Phase 4 전체 |
