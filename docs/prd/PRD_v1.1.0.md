# Product Requirements Document (PRD)
## CODE V 최적화 알고리즘 역공학 및 AI/ML 기반 광학 최적화 엔진 개발

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | **`v1.1.0`** (Phase 1–3 검증 결과 및 역공학 아키텍처 반영) |
| **이전 버전** | [PRD_v1.0.0.md](./PRD_v1.0.0.md) (보존됨) |
| **작성일** | 2026-12-27 |
| **프로젝트 저장소** | `dongil00seo-byte/optical-design-ai-optimization` |
| **HTML 리포트** | [PRD_v1.1.0.html](./PRD_v1.1.0.html) |
| **버전 이력** | [VERSION_HISTORY.md](./VERSION_HISTORY.md) |
| **연관 로드맵** | [ROADMAP_v1.0.0.md](../roadmap/ROADMAP_v1.0.0.md) |

---

## v1.0.0 → v1.1.0 주요 개정 내역 (Delta Summary)

1. **자동미분 백엔드 고도화 (Phase 1 검증 반영)**:
   - 광학 설계 특성($M \gg N$, 잔차 수백 개 ≫ 변수 수십 개)을 반영하여, 순수 NumPy `float64` **벡터화 Forward-Mode AD (`DualArray`) + 비구면 교점용 Exact Implicit Function Theorem (IFT)**를 1차 코어 엔진으로 채택함.
   - 별도 딥러닝 프레임워크 없이 PC·모바일 클라우드 샌드박스에서 54변수 10차 비구면 기준 **FD 대비 9.12배 가속, 오차 `1.298e-09`** 달성 확인. PyTorch는 Phase 4 신경망 학습(`requirements-ml.txt`)에 선택적 결합.
2. **KKT-DLS 수치 안정성 요구사항 구체화 (Phase 2 검증 반영)**:
   - **SVD Range-Nullspace KKT 풀이** + **Maratos 효과 방지용 $|\mu|$ 연동 적응형 L1 페널티** + **최종 SVD 제약 다양체 투영(Manifold Projection Polish)**을 필수 스펙으로 명문화.
   - Mobile 6P(54변수) `110.28 um → 3.70 um` (`eq = 8.62e-11`), Cooke Triplet `509.58 um → 19.36 um` (Global Escape `14.74 um`) 달성 확인.
3. **역공학(System ID) 스펙 확장 (Phase 3 검증 반영)**:
   - 단순 스칼라 $\lambda_t$ 추정을 넘어 **변수군별 상대 감쇠 가중치($w_{\text{curvature}}, w_{\text{thickness}}, w_{\text{asphere\_low}}, w_{\text{asphere\_high}}$)**, **Step-Halving($\alpha_t$) 탐지**, **Active-Set 역추정 정제**, **경험적 감쇠 가속 법칙($\lambda_{t+1}/\lambda_t$)** 식별을 공식 요구사항으로 반영.
   - 3대 통제 실험(Cooke 등식·Active-Set·Mobile 6P 54변수)에서 코사인 유사도 **`0.9975 ~ 1.0000`** 및 4개 변수군 가중치 소수점 둘째 자리 정확 복원 달성.
4. **PC ↔ 모바일 일자별 동기화 프로토콜 (`AGENTS.md`) 공식 편입**.

---

## 1. 제품 목표 및 검증 현황 (Phase 0 ~ Phase 3 완료 기준)

| 단계 | 핵심 산출물 | PRD KPI 기준 | 실측 달성 수치 (`v1.1.0`) | 상태 |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 1** | `src/raytracer/` (`DualArray` + IFT + `.seq` I/O) | 야코비안 상대 오차 $< 10^{-8}$ | Cooke `6.16e-10` / 6P `1.30e-09` (9.12x↑) | **PASS** |
| **Phase 2** | `src/optimizer/` (SVD KKT-DLS + Isshiki Escape) | 제약 오차 $< 10^{-5}$, 베이스라인 우위 | 6P `3.70 um` (`eq=8.6e-11`, L-BFGS 대비 74x↑) | **PASS** |
| **Phase 3** | `src/reverse_engineering/` (COM 로거 + System ID) | 스텝 코사인 유사도 $\ge 0.95$ | Regime A `1.0000` / B `0.9994` / C `0.9975` | **PASS** |
| **Phase 4** | `src/ml_optimizer/` (L2O · 생성형 · Surrogate) | 6P 목표 Merit 도달 사이클 $\ge 30\%$ 단축 | 다음 착수 대상 | **NEXT** |

---

## 2. Phase 4 (ML/DL 성능 개선) 상세 요구사항 (v1.1.0 구체화)

Phase 3 역공학에서 **변수군별 차등 감쇠($w_{\text{group}}$)**와 **조건수 변동에 따른 적응형 $\lambda_t$ 스케줄**이 수렴 속도를 좌우함을 정량 확인함에 따라, Phase 4 요구사항을 다음과 같이 구체화한다.

### FR-4.1. L2O Neural Damping & Low-Rank Preconditioner (`l2o_damping_net.py`)
- **입력 특징(Scale-Invariant Features)**:
  - $J_s^T J_s$의 특이값 스펙트럼 요약(최대/최소 특이값, 조건수 $\log_{10}\kappa$), 변수군별 gradient norm, 이전 스텝 gain ratio $\rho_{t-1}$, 활성 제약 개수
- **출력**:
  - 변수별 적응형 감쇠 벡터 $\boldsymbol{\lambda}_t \in \mathbb{R}_{>0}^N$ (Phase 3의 그룹 가중치 일반화) 및 선택적 저랭크(Rank-$k$) 비대각 보정항
- **학습 파이프라인**:
  - Stage 1: Phase 2/3 궤적 데이터셋(`data/trajectories/`) 기반 모방 학습(Supervised Warm-start)
  - Stage 2: 다단계(Unrolled) 수렴 가속 손실 최소화(동일 사이클 내 Merit 감소율 극대화)

### FR-4.2. 생성형 초기 구조 제안기 (`starting_point_gen.py`)
- 목표 광학 스펙(EFL, F/#, HFOV, TTL) 조건 하에 물리적으로 타당한 초기 렌즈 파라미터 분포를 생성(CVAE / Conditional Flow / Surrogate-Guided Sampling) → 즉시 물리 제약 투영 + Phase 2 `CodeVDLSOptimizer` 정밀 수렴 결합.

### FR-4.3. Differentiable FFT PSF/MTF & 멀티피직스 Surrogate (`surrogate_mtf.py`)
- Phase 1의 미분 가능 `opd_waves`로부터 동공 함수 $P(\rho_x, \rho_y) = A \exp(i 2\pi \cdot \text{OPD})$를 구성해 FFT 기반 미분 가능 PSF/MTF를 계산하고, RSoft/LightTools 시뮬레이션 Surrogate와 결합할 수 있는 인터페이스를 제공한다.

---

## 3. 실 CODE V PC ↔ 모바일 데이터 연동 워크플로우

1. **Windows CODE V PC**:
   ```bash
   python -m src.reverse_engineering.codev_trajectory_logger --preset cooke --cycles 20 --out data/trajectories/cooke_codev_live.json
   ```
2. **GitHub 푸시 → 모바일 Antigravity(Remote Agents)**:
   - `DampingIdentifier().identify(TrajectoryDataset.load_json("data/trajectories/cooke_codev_live.json"))` 실행으로 실제 상용 CODE V의 내부 감쇠·변수군 가중치·Active-Set 규칙을 즉시 식별하고 Phase 4 L2O 학습 데이터로 자동 편입한다.
