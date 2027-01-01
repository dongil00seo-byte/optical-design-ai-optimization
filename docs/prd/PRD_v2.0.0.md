# Product Requirements Document (PRD) — Next Generation v2.0
## 자유곡면 · 편광 · 공차 민감도(As-Built MTF) 통합 AI 광학 최적화 플랫폼

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | **`v2.0.0`** (Major Architectural Expansion: Freeform · Polarization · Tolerance Co-Optimization) |
| **이전 버전** | [PRD_v1.2.0.md](./PRD_v1.2.0.md) · [PRD_v1.1.0.md](./PRD_v1.1.0.md) · [PRD_v1.0.0.md](./PRD_v1.0.0.md) (보존됨) |
| **작성일** | 2027-01-01 |
| **프로젝트 저장소** | `dongil00seo-byte/optical-design-ai-optimization` |
| **HTML 리포트** | [PRD_v2.0.0.html](./PRD_v2.0.0.html) |
| **v1.x 종합 벤치마크** | [benchmark_v1.0.0.html](../reports/benchmark_v1.0.0.html) |
| **버전 이력** | [VERSION_HISTORY.md](./VERSION_HISTORY.md) |

---

## 1. v1.x 완료 성과 및 v2.0 전환 배경

### 1.1 v1.x (Phase 0 ~ Phase 5) 달성 요약
`v1.0.0 → v1.2.0`을 통해 **회전 대칭 순차 광학계(구면·10차 짝수 비구면)의 공칭(Nominal) 설계**를 대상으로 CODE V 역공학, `float64` 미분 가능 KKT-DLS 재현, 그리고 AI/ML 3대 트랙(L2O Neural Damping · 조건부 CVAE · 미분 가능 FFT PSF/MTF & 멀티피직스 Surrogate)을 완성하고 모든 KPI를 초과 달성했습니다([benchmark_v1.0.0.html](../reports/benchmark_v1.0.0.html) 참조):

| 영역 | v1.x 최종 달성 수치 | 상태 |
| :--- | :--- | :---: |
| **Forward-Mode AD + IFT (`float64`)** | 54변수 10차 비구면 FD 대비 **9.05x 가속**, 야코비안 오차 `1.30e-09` | 완료 |
| **SVD KKT-DLS + Global Escape** | Mobile 6P `110.28 → 3.70 μm` (`eq=8.62e-11`, L-BFGS 대비 74x 우위) | 완료 |
| **CODE V 역공학 (System ID)** | 3대 통제 실험 코사인 유사도 **`0.9975 ~ 1.0000`**, 4개 변수군 가중치 정확 복원 | 완료 |
| **L2O-DLS / CVAE / FFT MTF** | 6P **`2.83 μm`**, 사이클 **34.3~66.7%↓**, CVAE **33.4x↑**, MTF Adjoint **`6.14e-07`** | 완료 |

### 1.2 v2.0.0 전환이 필요한 실무적 한계 (Why Major v2.0?)
차세대 **스마트폰 폴디드 망원(Periscope) · 초박형 7P/8P · AR/VR Pancake · 차량용 HUD/LiDAR** 양산 모듈 개발에서는 v1.x의 공칭(Nominal)·회전 대칭 가정을 넘어 다음 4가지가 핵심 병목으로 대두됩니다:

1. **비회전 대칭 자유곡면(Freeform) 필수화**: 프리즘·미러 폴딩, AR/VR 도파관·팬케이크, 초광각 비대칭 수차 보정에 XY 다항식·Zernike·Forbes Q-type 자유곡면 및 3D Tilt/Decenter가 필수적입니다.
2. **편광(Polarization) & 다층 박막(Thin-Film) 결합**: AR/VR Pancake(1/4 파장판 + PBS 반사 폴딩), 고입사각(CRA > 35°) 스마트폰 AR 코팅 및 복굴절 플라스틱(COP/PC)에서의 편광 고스트·투과율 저하·Vector PSF 왜곡을 설계 단계에서 직접 제어해야 합니다.
3. **공칭(Nominal) 최적해 ≠ 양산(As-Built) 최적해**: 공칭 MTF만 극대화하면 곡률·비구면 민감도가 폭증하여 금형 편심·사출 수축·Active Alignment(AA) 공차 하에서 양산 수율이 급락합니다. **공차 민감도 및 Monte Carlo As-Built MTF 수율의 동시 미분 최적화**가 필수입니다.
4. **상용 SW Closed-Loop 실측 연동 & 부서 지식 환류**: Windows CODE V / RSoft / LightTools 실측 데이터를 자동 수집해 L2O·Surrogate를 지속 보정하고, 설계 변경 이력과 트러블슈팅을 부서 엔지니어링 지식베이스(LLM Wiki)로 축적해야 합니다.

---

## 2. v2.0.0 핵심 기능 요구사항 (Functional Requirements)

### FR-2.1 자유곡면(Freeform) & 3D 비대칭 좌표계 미분 광선추적기 (`src/raytracer/freeform.py`)
- **FR-2.1.1 (자유곡면 표면 표현)**:
  - 기존 회전 대칭 `EvenAsphere`에 더해 다음 3종 자유곡면 Sag $z(x, y)$ 및 2D 표면 법선 $(\partial z/\partial x, \partial z/\partial y)$을 `float64` Forward-Mode AD + Exact IFT로 구현한다:
    1. **XY Polynomial**: $z(x, y) = z_{\text{base}}(r^2) + \sum_{m+n \le P} C_{m,n} x^m y^n$
    2. **Fringe / Noll Zernike Polynomial**: $z(x, y) = z_{\text{base}}(r^2) + \sum_{j=1}^{37} Z_j(\rho, \theta)$ (정규화 반경 $R_{\text{norm}}$ 기준 직교 기저)
    3. **Forbes Q-type ($Q_{\text{bfs}}, Q_{\text{con}}$)**: 사출 금형 가공성·기울기 제어에 유리한 직교 비구면 기저
- **FR-2.1.2 (3D Decenter / Tilt & Folded Mirror)**:
  - CODE V 규약(`XDE, YDE, ZDE, ADE, BDE, CDE`, `DAR` Return)과 호환되는 3D 강체 좌표 변환 및 반사면(`REFL`) 순차 추적을 지원한다.
- **FR-2.1.3 (자유곡면 제조성 제약)**:
  - 표면 국부 곡률(Local Principal Curvature), 최대 경사각(Local Slope $\max |\nabla z|$), 사출/초정밀 가공(SPDT/DTM) 변곡점 제한을 미분 가능 부등식 제약으로 제공한다.

### FR-2.2 편광(Polarization) & 다층 박막(Thin-Film) 3D 추적 (`src/raytracer/polarization.py`)
- **FR-2.2.1 (3D Polarization Ray Tracing — $P$-Matrix)**:
  - Chipman의 3×3 편광 광선추적 행렬 $\mathbf{P}_{\text{total}} = \prod_k \mathbf{P}_k$를 광선별로 전파하여 $s/p$ Fresnel 진폭 투과·반사 계수, 위상 천이, Diattenuation 및 Retardance를 계산한다.
- **FR-2.2.2 (다층 유전체 코팅 & 지연판 모델)**:
  - 임의의 $L$-층 박막 스택($n_l, d_l$)에 대한 $2\times 2$ Characteristic Matrix와 1/4·1/2 파장판(QWP/HWP), 선형/원형 편광자, 반사형 편광자(PBS/DBEF) Jones 연산자를 지원한다.
- **FR-2.2.3 (Vector PSF/MTF & 편광 고스트 지표)**:
  - Track C의 `DifferentiableFFTMTF`를 2성분 벡터 동공 함수 $(E_x, E_y)$ 기반 **Vector PSF ($I = |E_x|^2 + |E_y|^2$)**로 확장하고, Pancake 광학계의 누설 고스트(Leakage Ghost) 비율을 미분 가능 손실 항으로 통합한다.

### FR-2.3 공차 민감도 & As-Built MTF 동시 최적화 (`src/tolerance/`)
- **FR-2.3.1 (해석적 1차·2차 공차 민감도 엔진)**:
  - 제작·조립 공차 벡터 $\boldsymbol{\delta} \in \mathbb{R}^{N_{\text{tol}}}$ (곡률/파워 Newton fringes, 중심두께 $\Delta t$, 표면/요소 Tilt & Decenter, 굴절률 $\Delta n_d$, 아베수 $\Delta V_d$, 비구면 형상 오차)에 대한 MTF/WFE 야코비안 $\mathbf{S}_{\text{tol}} = \frac{\partial \mathbf{f}}{\partial \boldsymbol{\delta}}$를 1회 AD 패스로 산출한다.
- **FR-2.3.2 (미분 가능 보상기 — Active Alignment 내장)**:
  - 실제 카메라 모듈 공정(Active Alignment: 센서 $z$-focus, $\theta_x/\theta_y$ tilt, $x/y$ shift)을 선형 최소자승 보상기 $\Delta\mathbf{u}^*(\boldsymbol{\delta}) = -(\mathbf{J}_u^T \mathbf{J}_u + \epsilon I)^{-1} \mathbf{J}_u^T \mathbf{S}_{\text{tol}} \boldsymbol{\delta}$로 모델링하여 **보상 후 잔여 수차(Post-AA Residual)**의 공차 민감도를 직접 최소화한다.
- **FR-2.3.3 (Tolerance-Desensitized KKT-DLS & Monte Carlo Yield 최적화)**:
  - 기존 공칭 Merit $\Phi_{\text{nom}}(\mathbf{x})$에 RSS 공차 민감도 페널티 및 Soft-Quantile(90th-percentile) Monte Carlo As-Built MTF 손실을 결합한다:
    $$\Phi_{\text{as-built}}(\mathbf{x}) = \Phi_{\text{nom}}(\mathbf{x}) + w_{\text{tol}} \|\mathbf{W}_{\text{tol}} \mathbf{S}_{\text{eff}}(\mathbf{x})\|_F^2 + w_{\text{yield}} \cdot \text{CVaR}_{0.90}\!\left(\mathcal{L}_{\text{MTF}}(\mathbf{x} + \boldsymbol{\delta}_s)\right)$$
  - L2O Neural Damping이 공차 민감도 항의 높은 비선형성까지 반영해 안정적으로 수렴하도록 확장한다.

### FR-2.4 상용 SW Closed-Loop 교차 검증 & Active-Learning Surrogate (`src/validation/`)
- **FR-2.4.1 (CODE V `.seq` 자동 양방향 교차 검증)**:
  - `data/exports/*.seq`를 Windows CODE V COM으로 자동 로드하여 EFL/BFL/TTL, RMS Spot, Polychromatic MTF, Distortion, CRA, TOR(공차 해석) 결과를 JSON으로 덤프하고 자체 엔진과 자동 diff 리포트를 생성한다.
- **FR-2.4.2 (실 CODE V 궤적 기반 L2O Continual Fine-Tuning)**:
  - 실 CODE V `AUT; MXC 1; GO` 수집 궤적을 `L2ODampingNetwork` Stage 1/2에 자동 편입해 상용 엔진 특화 가속 정책을 지속 고도화한다.
- **FR-2.4.3 (Active-Learning LightTools / RSoft Surrogate)**:
  - 앙상블/GP 불확실성이 큰 설계 영역만 선별해 LightTools(Ghost/Stray Light) · RSoft(회절/메타렌즈) 시뮬레이션을 요청하는 능동 학습 루프를 제공한다.

### FR-2.5 설계 이력 자동 아카이빙 (LLM Wiki 연계 인터페이스)
- 매 최적화 실행 시 설계 스펙, 초기/최종 `.seq` 경로, 공칭·As-Built MTF 표, 주요 활성 제약(Active Constraints), 트레이드오프 요약을 표준 Markdown/YAML Frontmatter 카드로 자동 출력하여 부서 LLM Wiki(`raw/` → `wiki/`)에 즉시 인제스트(Ingest)할 수 있도록 한다.

---

## 3. 비기능 요구사항 (Non-Functional Requirements — v2.0)

| 분류 | 요구사항 |
| :--- | :--- |
| **수치 정밀도** | 전 구간 `float64` 강제. 자유곡면 교점 및 3D 편광 행렬의 유한차분 대비 야코비안 상대 오차 $< 10^{-8}$, CODE V 교차 검증 상면 교점 오차 $< 10^{-6}\text{ mm}$. |
| **성능 & 가속** | 크로스 플랫폼 NumPy/SciPy 코어(`requirements.txt`) 유지 + 대규모 Monte Carlo As-Built MTF(500~2,000 샘플) 및 자유곡면 배치 추적용 선택적 GPU(PyTorch/JAX) 가속 백엔드 분리(`requirements-ml.txt`). |
| **모듈 격리** | Windows COM(`win32com`) 코드는 `src/optical_integrator.py`, `src/reverse_engineering/codev_trajectory_logger.py`, `src/validation/codev_cross_validator.py`에만 엄격 격리. |
| **재현성 & 불변 문서** | 모든 v1.x 문서·벤치마크 스냅샷 불변 보존, 신규 확장 결과는 `v2.x.y` 및 `docs/reports/benchmark_v2.x.x.html`로 누적 아카이빙. |

---

## 4. v2.0.0 성공 지표 (KPIs & Acceptance Criteria)

| KPI 영역 | 목표 기준 | 검증 방법 |
| :--- | :--- | :--- |
| **1. 자유곡면 정밀도** | XY Polynomial(6차) · Zernike(37항) Ray-Surface 교점 및 야코비안 오차 $< 10^{-8}$ (vs FD & CODE V) | 단위 테스트 + CODE V `.seq` 교차 검증 |
| **2. 편광 추적 정합성** | 다층 박막 Fresnel 투과율 및 Pancake QWP/PBS 편광 상태 오차 $< 10^{-6}$ (이론/CODE V `POL` 대비) | 해석적 Jones/Mueller 테스트 + CODE V `POL` |
| **3. 공차 민감도 저감** | Mobile 6P 기준 공칭 MTF 손실 $\le 3\%$p 이내에서 **As-Built 90th-percentile MTF@100lp/mm $\ge +15\%$p 향상** (또는 MTF 수율 80% → 95%+) | 500-Trial Monte Carlo + AA 보상기 검증 |
| **4. 상용 SW 교차 검증** | Exported `.seq`의 CODE V 실측 EFL/Spot/MTF와 자체 엔진 편차 **$< 1\%$** (EFL $< 10^{-4}\text{ mm}$) | Windows CODE V COM 자동 검증 리포트 |
| **5. L2O 자유곡면 가속** | 자유곡면·공차 동시 최적화(변수 $N \ge 80$)에서도 표준 KKT-DLS 대비 목표 Merit 도달 사이클 **$\ge 30\%$ 단축** | 벤치마크 스위트 `benchmark_v2.0.0.html` |

---

## 5. v2.0 단계별 개발 마일스톤 (Phase 6 ~ Phase 9)

| 단계 | 기간(예상) | 핵심 산출물 | 검증 게이트 |
| :--- | :---: | :--- | :--- |
| **Phase 6** | 3주 | `src/raytracer/freeform.py` (XY Poly, Zernike, Forbes Q, 3D Tilt/Decenter, Folded Mirror) | 자유곡면 AD vs FD $< 10^{-8}$, Periscope/HUD 프리셋 검증 |
| **Phase 7** | 3주 | `src/raytracer/polarization.py` (3D $P$-matrix, Thin-Film, QWP/PBS, Vector FFT PSF/MTF) | Pancake 편광 고스트 및 Vector MTF 정합성 통과 |
| **Phase 8** | 4주 | `src/tolerance/` (해석적 공차 야코비안, AA 보상기, Monte Carlo As-Built MTF 동시 최적화 + L2O 연동) | Mobile 6P As-Built 90% MTF $\ge +15\%$p 향상 |
| **Phase 9** | 2주 | `src/validation/codev_cross_validator.py`, Active-Learning Surrogate, LLM Wiki 카드 출력기, `benchmark_v2.0.0.html` | Windows CODE V / LightTools 실측 교차 검증 $< 1\%$ |

---

## 6. v2.0 리스크 및 대응 방안

| 리스크 | 영향도 | 대응 방안 |
| :--- | :---: | :--- |
| 자유곡면 고차 항(XY/Zernike)으로 인한 다중 교점·Newton 발산 | 높음 | 구면/원추 기저 교점 워밍업 + Damped Newton + 유효 조리개 클램핑 + IFT 특이점 안전 가드 |
| Monte Carlo As-Built MTF 동시 최적화의 연산량 폭증 | 높음 | 1차/2차 해석적 공차 민감도(RSS + AA 보상기)를 주 손실로 두고, 중요도 샘플링(Quasi-Monte Carlo Sobol 32~64샘플) + 선택적 GPU 배치 가속 병행 |
| 편광/박막 코팅 데이터의 사내 기밀 유출 우려 | 높음 | 모든 코팅 처방·공차 스펙은 로컬/사내 온프레미스 환경에서만 처리하며 공개 저장소에는 표준 문헌 프리셋만 커밋 |
| 공칭 성능과 공차 둔감화 간의 과도한 트레이드오프 | 중간 | 파레토 프런트(Pareto Front: 공칭 MTF vs As-Built 수율) 탐색 모드 제공 및 제약 조건(공칭 MTF 하한) 명시 |
