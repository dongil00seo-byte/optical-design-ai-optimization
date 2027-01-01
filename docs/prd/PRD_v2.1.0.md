# Product Requirements Document (PRD)
## 오픈소스(Optiland · SciPy) DLS 역공학, 감쇠 구조 판별 및 NNLS Merit 가중치 복원 확장

| 항목 | 내용 |
| :--- | :--- |
| **문서 버전** | **`v2.1.0`** (Phase 3B: 오픈소스 Optiland 0.7.0 KKT-DLS 화이트박스 교차검증 · 감쇠유형 자동판별 · NNLS Merit 가중치 역추정 · 다중 솔버 벤치마크) |
| **이전 버전** | [PRD_v2.0.0.md](./PRD_v2.0.0.md) · [PRD_v1.2.0.md](./PRD_v1.2.0.md) · [PRD_v1.1.0.md](./PRD_v1.1.0.md) · [PRD_v1.0.0.md](./PRD_v1.0.0.md) (불변 보존됨) |
| **작성일** | 2027-01-01 |
| **프로젝트 저장소** | `dongil00seo-byte/optical-design-ai-optimization` |
| **HTML 리포트** | [PRD_v2.1.0.html](./PRD_v2.1.0.html) |
| **버전 이력** | [VERSION_HISTORY.md](./VERSION_HISTORY.md) |
| **연관 논의** | [discussion_v1.2.0.html](../discussions/discussion_v1.2.0.html) |

---

## v2.0.0 → v2.1.0 주요 개정 내역 (Delta Summary)

1. **오픈소스 실물 DLS 타깃 오라클 도입 (`src/reverse_engineering/optiland_trajectory_logger.py`)**:
   - 상용 CODE V COM 라이선스 없이도 Windows PC·Linux·모바일 클라우드에서 실물 KKT-DLS 엔진을 역공학·검증할 수 있도록 **Optiland 0.7.0 네이티브 KKT-DLS(`LevenbergController` / Goldfarb-Idnani `KKTController`)** 및 **SciPy TRF** 연동 로거를 공식 편입함.
   - 자체 `float64` Forward-Mode AD 광선추적기를 Optiland의 `Evaluator` + `SupportsConstraints` 프로토콜에 브리지(`OptilandLensEvaluator`)하고, Optiland 내부 상태(`lam`, `d`, `active_set`, `multipliers`, `sigma`)를 동시에 기록하는 **화이트박스 vs. 블랙박스 1:1 교차검증 체계**를 확립함.
   - Optiland 자체 광선추적기(`CookeTriplet` + `minimize(method="dls")`) 상호운용성까지 검증 완료.
2. **역최적화기(`DampingIdentifier`) 2대 핵심 고도화**:
   - **FR-3.4 감쇠 행렬 구조 자동 판별 (`DampingStructureResult`)**: 동일 컬럼-정규화 좌표계에서 **Additive ($D=I$)** vs. **Multiplicative ($D=\operatorname{diag}(\|J_{:,j}\|_2)$)** vs. **Group-Weighted Multiplicative ($D=\operatorname{diag}(\sqrt{w_g}\|J_{:,j}\|_2)$)** 를 자동 분류(Parsimony/BIC 규칙 적용).
   - **FR-3.5 미지 Merit Function 가중치 역추정 (`MeritWeightRecoveryResult`)**: KKT 영공간 투영($V_2^T C_{\mathcal{A}}^T = 0$)으로 미지 라그랑주 승수를 소거한 뒤 **대칭 단체-제약 비음수 최소제곱(Symmetric Simplex-Constrained NNLS)**으로 숨겨진 필드 가중치(`WTF`) 및 파장 가중치(`WTW`)를 블라인드 복원함.
3. **다중 오픈소스 솔버 벤치마크 및 차세대 베이스라인 발견**:
   - Mobile 6P 10차 비구면(54변수)에서 Optiland Moré Multiplicative DLS가 **`0.84 μm`**(Additive `7.88 μm` 대비 9.4배, Phase 2 KKT-DLS `3.70 μm` 대비 4.4배, Phase 4 L2O-DLS `2.83 μm` 대비 3.4배 우수)를 달성함을 실증.
   - 핵심 원인으로 규명된 **(a) Trust-Region 반경 기반 Moré-Hebden Secular Equation**과 **(b) Second-Order Correction (SOC)**을 v2.x 차세대 L2O/자유곡면 최적화기 통합 요건으로 반영함.

---

## 1. Phase 3B (v2.1.0) 실측 검증 결과 요약

### 1.1 Optiland 0.7.0 화이트박스 vs. 블랙박스 역공학 교차검증

| 타깃 오라클 (Optiland 0.7.0) | 실제 감쇠 모드 | 블라인드 판별 결과 | 판별 마진 | 스텝 코사인 유사도 | Active-Set 일치율 | $\log_{10}\lambda$ 상관계수 / 중앙 오차 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cooke `EFL_eq` (`x_scale=1.0`)** | `additive` | **`additive`** (PASS) | **98.4%** | **`0.999895`** | **`100.0%`** | **`0.9992`** / **`0.08%`** |
| **Cooke `EFL_eq` (`x_scale="jac"`)** | `multiplicative_more` | **`multiplicative`** (PASS) | **64.7%** | **`0.969321`** | **`100.0%`** | `0.5117` / `39.61%` *(단조 Moré 플로어 차이)* |
| **Cooke 4-제약 Active-Set 충돌** | `additive` | **`additive`** (PASS) | `4.2%` *(근사 무감쇠 영역)* | **`0.967923`** | **`92.9%`** | **`0.9971`** / **`0.00%`** |
| **Optiland 자체 `CookeTriplet` 광선추적** | Native `minimize("dls")` | — | — | — | `['#0 f2 == 50']` | EFL `47.517 → 50.0001 mm` (`err=1.02e-4`) |

### 1.2 미지 Merit 가중치 역추정 (KKT-Projected Symmetric NNLS)

| 실험 케이스 | 실제 정규화 가중치 | 블라인드 NNLS 복원 가중치 | 스텝 오차 변화 | 코사인 유사도 변화 | 최대 가중치 상대 오차 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **2A: 숨겨진 필드 가중치 (`WTF = 1:3:6`, Optiland `jac`)** | `0.300 : 0.900 : 1.800` | **`0.309 : 0.947 : 1.744`** | `0.807 → 0.180` | `0.320 → 0.982` | **`5.19%`** |
| **2B: 숨겨진 파장 가중치 (`WTW = 4:1:1.5`, Optiland `add`)** | `1.846 : 0.462 : 0.692` | **`1.792 : 0.430 : 0.778`** | `0.233 → 0.118` | `0.876 → 0.932` | **`12.38%`** |

### 1.3 다중 오픈소스 솔버 벤치마크 (Cooke Triplet N=12 & Mobile 6P N=54)

| 벤치마크 렌즈 | 최적화기 | 스텝 / 시간 | Final Merit | Mean RMS Spot | 등식 오차 | 부등식 오차 | 블라인드 지문 (Type / Cos) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Detuned Cooke Triplet** (`N=12`, 10 제약) | **Optiland DLS (`x_scale="jac"`)** | 14 / 0.20s | **`1.067e-04`** | **`13.88 μm`** | `2.84e-14` | `2.38e-14` | `additive` (`0.9888`) *(무감쇠 근접)* |
| | Optiland DLS (`x_scale=1.0`) | 15 / 0.31s | `1.067e-04` | `13.88 μm` | `0.00e+00` | `0.00e+00` | `additive` (`0.9886`) |
| | CODE V KKT-DLS (Ours) | 35 / 1.87s | `2.342e-04` | `19.36 μm` | `7.94e-10` | `0.00e+00` | `multiplicative` (`0.8138`) |
| | SciPy TRF (`x_scale="jac"`) | 50 / 1.18s | `5.174e-04` | `30.25 μm` | `2.78e-07` | `2.49e-07` | `multiplicative` (`0.9945`) |
| **Mobile 6P 10차 비구면** (`N=54`, 20+ 제약) | **Optiland DLS (`x_scale="jac"`)** | 35 / 1.52s | **`3.642e-07`** | **`0.84 μm`** | `1.41e-08` | `0.00e+00` | `multiplicative` (`0.6555`) |
| | SciPy TRF (`x_scale="jac"`) | 55 / 2.27s | `1.475e-06` | `1.67 μm` | `3.79e-06` | `3.76e-08` | `multiplicative` (`0.3228`) |
| | L2O-DLS (Phase 4 Track A) | 35 / — | `4.136e-06` | `2.83 μm` | `2.01e-09` | `0.00e+00` | — |
| | CODE V KKT-DLS (Ours) | 35 / 2.15s | `7.507e-06` | `3.70 μm` | **`8.62e-11`** | **`3.64e-13`** | `multiplicative` (`0.8887`) |
| | Optiland DLS (`x_scale=1.0`) | 35 / 1.33s | `3.277e-05` | `7.88 μm` | `4.32e-11` | `1.52e-12` | **`additive`** (**`0.9843`**) |

---

## 2. v2.x (Phase 6–9) 연계 요건
1. **무라이선스 대규모 L2O 궤적 증강**: `OptilandDLSLogger` + `CodeVDLSOptimizer` + `SciPyTRFLogger`를 결합해 자유곡면·다층박막·공차 문제의 다중 솔버 학습 궤적을 CODE V 라이선스 없이 대량 자동 생성한다.
2. **Trust-Region + SOC 통합**: Phase 6+ 자유곡면 최적화기 및 L2O-DLS에 Optiland에서 실증된 **Moré-Hebden Secular Equation Trust-Region + Second-Order Correction(SOC)**을 결합한다.
