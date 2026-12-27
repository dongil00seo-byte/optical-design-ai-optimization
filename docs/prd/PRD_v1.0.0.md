# Product Requirements Document (PRD)
## CODE V 최적화 알고리즘 역공학 및 AI/ML 기반 광학 최적화 엔진 개발

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | `v1.0.0` (Initial Baseline) |
| **작성일** | 2026-12-27 |
| **프로젝트 저장소** | `dongil00seo-byte/optical-design-ai-optimization` |
| **HTML 리포트** | [PRD_v1.0.0.html](./PRD_v1.0.0.html) |
| **버전 이력** | [VERSION_HISTORY.md](./VERSION_HISTORY.md) |
| **연관 로드맵** | [ROADMAP_v1.0.0.md](../roadmap/ROADMAP_v1.0.0.md) |

---

## 1. 배경 및 문제 정의 (Background & Problem Statement)

상용 광학 설계 소프트웨어인 **CODE V**의 자동 최적화(`AUT`)와 전역 탐색(`GS`, Global Synthesis)은 업계 표준 수준의 수렴 성능과 제약 조건 만족도를 제공하지만, 다음과 같은 구조적 한계와 연구적 과제가 존재합니다.

1. **블랙박스 최적화 구조**: `AUT` 내부의 감쇠 스케줄링(Adaptive Damping), 변수 스케일링(곡률 vs. 고차 비구면 계수), Active-Set 제약 전환, Step Optimization 메커니즘이 비공개여서 맞춤형 개선이나 AI 결합이 어렵습니다.
2. **고차 비구면 및 다변수 Ill-Conditioning**: 6P/7P 스마트폰 카메라 렌즈처럼 비구면 계수($A_4 \sim A_{16}$)가 다수 포함된 시스템에서는 대각 Damping 기반 DLS가 좁은 협곡(Narrow Valley)에서 지그재그 수렴하거나 발산합니다.
3. **초기 설계(Starting Point) 의존성과 높은 전역 탐색 비용**: DLS는 국소 최적화기이므로 초기 구조에 민감하며, `GS`는 수많은 조합을 탐색해야 해 장시간이 소요됩니다.
4. **기하광학-파동광학-이미지 품질 분리 최적화**: CODE V는 MTF 직접 최적화가 느려 주로 TRA/OPD 대리 지표를 사용하며, RSoft(회절)·LightTools(미광)와의 End-to-End 동시 최적화가 어렵습니다.

---

## 2. 제품 목표 및 핵심 가치 (Objectives & Value Proposition)

본 프로젝트는 **① 합법적인 입출력 궤적 기반 역공학(Black-Box / Grey-Box System Identification)**으로 CODE V의 최적화 동작을 정량 규명하고, **② PyTorch(`float64`) 기반의 미분 가능(Differentiable) KKT-DLS 엔진으로 이를 재현**한 뒤, **③ ML/DL(L2O, 생성형 초기 구조, Neural Surrogate)을 결합해 기존 CODE V의 수렴 속도·전역 탐색·최종 광학 성능을 뛰어넘는 차세대 하이브리드 광학 최적화 플랫폼**을 구축하는 것을 목표로 합니다.

---

## 3. 타겟 사용자 및 활용 시나리오 (Target Users & Use Cases)

- **광학 설계 엔지니어**: 기존 `.seq` 렌즈 처방을 그대로 불러와 AI 기반 초기 구조 제안 및 고속 정밀 최적화를 수행하고, 결과를 다시 CODE V에서 검증합니다.
- **광학-AI 연구자**: CODE V 라이선스가 없는 리눅스/클라우드/모바일 환경에서도 표준화된 궤적 데이터(`data/*.json`)와 미분 가능 광선추적기를 이용해 새로운 ML/DL 최적화 알고리즘을 실험·벤치마킹합니다.
- **멀티피직스 통합 담당자**: CODE V(기하광학) + RSoft(회절) + LightTools(미광) 지표를 Neural Surrogate로 통합해 End-to-End 최적화를 수행합니다.

---

## 4. 기능 요구사항 (Functional Requirements)

### FR-1. CODE V 최적화 궤적 수집 및 역공학 (Reverse Engineering)
- **FR-1.1 (COM API 1-Cycle Probing)**: Windows CODE V COM API를 통해 `AUT; MXC 1; GO`를 사이클 단위로 실행하고 매 스텝의 변수 벡터 $\mathbf{x}_t$, Merit Function $\Phi_t$, 제약 조건 $\mathbf{c}_t$, 이동 스텝 $\Delta \mathbf{x}_t^{\text{CV}}$를 구조화된 JSON/CSV로 저장한다.
- **FR-1.2 (역최적화 식별기)**: 동일 상태 $\mathbf{x}_t$에서 계산된 해석적 야코비안 $(J_t, C_t)$를 이용해 실제 CODE V 스텝 $\Delta \mathbf{x}_t^{\text{CV}}$를 가장 잘 설명하는 내부 파라미터 $(\lambda_t, D_t, \alpha_t, \mathcal{A}_t)$를 역추정한다.
- **FR-1.3 (통제 실험 스위트)**: Singlet, Doublet, Cooke Triplet, 6P Mobile Lens 벤치마크에서 등식 제약, 부등식 경계 충돌, 임계각(TIR) 근접 시나리오의 동작 프로파일을 자동 리포트한다.

### FR-2. 미분 가능 광학 엔진 (Differentiable Optical Engine)
- **FR-2.1 (`.seq` 파서/라이터)**: CODE V `.seq` 파일의 표면 곡률, 두께, 재질($n_d, V_d$ / 분산식), 조리개(STO), 짝수 비구면 계수($k, A_4 \dots A_{16}$), 필드/파장 정의를 상호 변환한다.
- **FR-2.2 (고정밀 미분 가능 Ray Tracer)**: PyTorch `float64` 기반으로 구면 및 짝수 비구면 순차 광선 추적을 구현하고, `torch.func.jacrev`로 유한차분 오차 없는 정확한 야코비안 $J, C$를 계산한다.
- **FR-2.3 (Merit Function & 물리 제약 모듈)**: TRA RMS Spot Size, Wavefront OPD, EFL, TTL, 중심/가장자리 두께(CT/ET), Distortion, CRA(Chief Ray Angle)를 미분 가능한 텐서 연산으로 제공한다.

### FR-3. CODE V 스타일 KKT-DLS 최적화기 재현 (Solver Reproduction)
- **FR-3.1 (Exact Lagrange Multiplier KKT Solver)**: 단순 Penalty가 아닌 KKT 블록 선형 시스템을 풀어 제약 조건을 고정밀로 만족시킨다.
- **FR-3.2 (Active-Set 부등식 제어)**: 라그랑주 승수 $\mu_i$ 부호 및 경계 위반 여부에 따라 부등식 제약 집합 $\mathcal{A}$를 동적으로 편입/해제한다.
- **FR-3.3 (Adaptive Multiplicative Damping & Line Search)**: 변수 스케일 정규화 행렬 $D$, Trust-Region 기반 $\lambda$ 업데이트, 다중 후보 스텝 탐색(Step Optimization)을 제공한다.
- **FR-3.4 (Global Escape 탐색)**: Escape Function(Isshiki 방식) 또는 Saddle-Point 섭동과 로컬 KKT-DLS를 결합해 다중 국소 최적해를 탐색한다.

### FR-4. ML/DL 기반 성능 개선 모듈 (AI-Enhanced Optimization)
- **FR-4.1 (L2O Neural Damping / Preconditioner)**: $J^T J$의 스펙트럼 특성 및 과거 스텝 이력을 입력받아 변수별 최적 Damping/Preconditioner를 출력하는 신경망을 학습한다(모방 학습 + Unrolled 미세조정).
- **FR-4.2 (생성형 초기 구조 제안기)**: 목표 광학 스펙(FOV, F/#, TTL) 조건 하에 유망한 초기 렌즈 처방을 다수 생성(CVAE/Diffusion)하여 KKT-DLS의 초기값으로 공급한다.
- **FR-4.3 (Differentiable MTF/PSF & Surrogate 통합)**: FFT 기반 미분 가능 PSF/MTF 또는 RSoft/LightTools 회절·미광 Surrogate를 Merit Function에 결합한다.

### FR-5. 문서 및 버전 이력 관리 시스템
- **FR-5.1 (불변 버전 아카이빙)**: PRD, 개발 로드맵, 논의 기록은 `vMAJOR.MINOR.PATCH` 규칙으로 파일명 버전을 부여하며, 기존 버전 파일을 덮어쓰지 않고 보존한다.
- **FR-5.2 (HTML 포털 & 오프라인 열람)**: 모든 핵심 문서와 논의 기록을 반응형 HTML로 저장하고 `docs/index.html`에서 버전별 이력을 한눈에 탐색할 수 있어야 한다.

---

## 5. 비기능 요구사항 (Non-Functional Requirements)

| 분류 | 요구사항 |
| :--- | :--- |
| **수치 정밀도** | Ray Tracer 및 KKT 풀이 전 구간 `float64` 연산 강제. CODE V 광선 교점 대비 오차 $< 10^{-7}\text{ mm}$ 목표. |
| **플랫폼 분리** | CODE V COM 의존 코드는 `src/reverse_engineering/` 및 `optical_integrator.py`에 격리. 나머지 전체 엔진은 Windows/Linux/클라우드 샌드박스(Antigravity Remote Agents)에서 독립 실행 가능해야 함. |
| **재현성** | 모든 실험은 랜덤 시드, 렌즈 `.seq`, 설정 YAML, 결과 메트릭을 아카이빙하여 100% 재현 가능해야 함. |
| **법적/윤리적 준수** | 상용 SW의 바이너리 디컴파일·크랙을 일절 수행하지 않으며, 공식 문서화된 COM/매크로 인터페이스를 통한 입출력 관측만 사용함. |

---

## 6. 성공 지표 (KPIs & Acceptance Criteria)

1. **광선 추적 정합성**: Cooke Triplet 및 6P 렌즈 기준, 자체 PyTorch Ray Tracer의 상면 교점 및 EFL이 CODE V 결과와 **$10^{-6}\text{ mm}$ 이내** 일치.
2. **최적화 재현도**: 동일 초기 렌즈에서 자체 KKT-DLS가 CODE V `AUT` 최종 Merit Function 대비 **$\pm 5\%$ 이내** 성능을 달성하고 모든 물리 제약을 오차 $10^{-5}$ 이내로 만족.
3. **역공학 설명력**: CODE V `MXC 1` 궤적 데이터에서 역추정 모델의 스텝 방향 코사인 유사도 **$\ge 0.95$** 달성.
4. **AI 성능 개선**:
   - L2O Neural Damping 적용 시 비구면 6P 렌즈의 목표 Merit 도달 사이클 수 **기존 DLS 대비 $\ge 30\%$ 단축**.
   - 생성형 초기 구조 + KKT-DLS 하이브리드 파이프라인이 무작위 초기화 대비 **동일 시간 내 더 낮은 전역 Merit Function** 달성.

---

## 7. 범위 외 (Out of Scope for v1.0)

- 비순차(Non-Sequential) Monte Carlo 광선추적기 자체 구현 (LightTools COM 연동 또는 Surrogate로 대체)
- 자유곡면(Freeform Zernike/XY Polynomial) 및 편광(Polarization) 추적 (`v2.0` 확장 고려)
- 상용 GUI 데스크톱 애플리케이션 패키징 (초기에는 Python CLI/스크립트 및 HTML 리포트 중심)

---

## 8. 리스크 및 대응 방안 (Risks & Mitigations)

| 리스크 | 영향도 | 대응 방안 |
| :--- | :---: | :--- |
| CODE V 라이선스 PC 상시 접근 불가 | 높음 | PC에서 표준 렌즈군 궤적 데이터를 선제 추출해 `data/`로 커밋하고, 모바일/클라우드에서는 오프라인 데이터 기반으로 개발 |
| 고차 비구면 Ray-Surface 교점 Newton 발산 | 높음 | 구면 근사 초기값 + Damped Newton + 안전 유효 반경(Aperture Clamp) 적용 |
| KKT 행렬 특이(Singular) 문제 | 중간 | SVD/QR 기반 Regularized KKT 풀이 및 중복 제약 자동 탐지 |
| ML 모델의 물리적 불가능 렌즈 생성(두께 음수/교차) | 높음 | 생성 직후 물리 투영(Projection) 및 KKT-DLS 정밀 보정 단계 필수 결합 |
