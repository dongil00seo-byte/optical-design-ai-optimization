# Optical Design Integration & Optimization (CODE V · RSoft · LightTools vs. AI)

기하 광학(CODE V), 파동/회절 광학(RSoft), 비순차 시스템 해석(LightTools)의 Python COM 통합 프레임워크와 **광학 최적화(DLS) vs. 딥러닝 최적화(Adam)** 비교 분석 자료를 정리한 저장소입니다.

## 📂 디렉터리 구조
- `docs/`: 버전별 이력 관리 문서 포털 (`vMAJOR.MINOR.PATCH` 불변 아카이빙)
  - `docs/index.html`: PRD · 개발 로드맵 · 기술 논의 HTML 통합 버전 허브
  - `docs/CHANGELOG.md`: 전체 문서 통합 변경 이력
  - `docs/prd/`: PRD 버전별 원본(`PRD_v1.0.0.*`, `PRD_v1.1.0.*`, `PRD_v1.2.0.*`, `PRD_v2.0.0.*`, `PRD_v2.1.0.*`, `VERSION_HISTORY.md`)
  - `docs/reports/`: Phase 5 종합 벤치마크 HTML 리포트(`benchmark_v1.0.0.html`)
  - `docs/roadmap/`: 개발 로드맵 버전별 문서(`ROADMAP_v1.0.0.md`, `ROADMAP_v1.0.0.html`)
  - `docs/discussions/`: 기술 논의 버전별 HTML 스냅샷(`discussion_v1.0.0.html`, `discussion_v1.1.0.html`, `discussion_v1.2.0.html`, `VERSION_HISTORY.md`)
  - `docs/daily/`: PC ↔ 모바일 Antigravity 일자별 동기화 로그 (`YYYY-MM-DD.md`, `daily_YYYY-MM-DD.html`)
- `AGENTS.md`: PC·모바일 Antigravity 공용 작업 규칙 및 일일 동기화 프로토콜
- `data/`: Phase 3 궤적 데이터(`data/trajectories/*.json`), 벤치마크 리포트(`data/reports/*.json`), 상용 CODE V 교차 검증용 `.seq` 내보내기(`data/exports/*.seq`)
- `assets/`: 6P 스마트폰 카메라 렌즈 기반 AI-광학 통합 최적화 컨셉 일러스트
- `src/`: Python 광학 엔진 및 자동화 스크립트
  - `src/raytracer/`: **Phase 1 미분 가능 광학 엔진** (`DualArray` float64 AD, `.seq` 파서, 구면/비구면 3D 광선추적기, TRA/OPD Merit & 물리 제약 야코비안)
  - `src/optimizer/`: **Phase 2 CODE V 최적화기 재현** (`CodeVDLSOptimizer` KKT-DLS + Active-Set + IMP, `GlobalEscapeOptimizer` Isshiki 탐색, Penalty-Adam/L-BFGS-B 베이스라인)
  - `src/reverse_engineering/`: **Phase 3/3B CODE V & 오픈소스 역공학 & System ID** (`codev_trajectory_logger.py` Windows COM 프로버, `optiland_trajectory_logger.py` Optiland 0.7+ KKT-DLS & SciPy TRF 화이트박스 로거, `synthetic_oracle.py`, `damping_identifier.py` 감쇠구조 판별 + KKT-Projected NNLS Merit 가중치 역추정기)
  - `src/ml_optimizer/`: **Phase 4 AI/ML 광학 최적화 엔진** (`l2o_damping_net.py` L2O Neural Damping + Low-Rank Preconditioner, `starting_point_gen.py` 조건부 CVAE 제안기, `surrogate_mtf.py` 미분 가능 FFT PSF/MTF & 멀티피직스 Surrogate, `hybrid_pipeline.py` 통합 파이프라인)
  - `src/phase1_benchmark_demo.py`: Cooke Triplet & 6P 10차 비구면 렌즈 정밀도/속도 벤치마크 데모
  - `src/phase2_benchmark_demo.py`: CODE V KKT-DLS vs. L-BFGS-B vs. Adam 및 Global Escape 비교 벤치마크
  - `src/phase3_reverse_engineering_demo.py`: 3대 통제 실험 기반 CODE V 역공학 및 변수군 가중치 복원 벤치마크
  - `src/phase3b_opensource_benchmark_demo.py`: Optiland 0.7+ 화이트박스 교차검증, NNLS Merit 가중치 복원(`WTF`/`WTW`), 다중 솔버(Optiland DLS vs. KKT-DLS vs. SciPy TRF) 벤치마크
  - `src/phase4_ml_benchmark_demo.py`: L2O-DLS 6P 가속, CVAE 초기 구조 제안, FFT MTF/멀티피직스 통합 벤치마크
  - `src/phase5_report_builder.py`: 종합 벤치마크 HTML 리포트(`benchmark_v1.0.0.html`) 및 CODE V `.seq` 내보내기 빌더
  - `optical_integrator.py`: CODE V, RSoft, LightTools COM 객체 연결 및 워크플로우 제어
  - `mtf_psf_analyzer.py`: MTF / PSF 계산 명령 실행 및 결과 파싱 템플릿
  - `dls_vs_adam_demo.py`: Rosenbrock 협곡 함수를 활용한 DLS(Gauss-Newton + Damping) vs. Adam 수렴 경로 비교 데모
- `tests/`: Phase 1–5 + Phase 3B 오픈소스 역공학 검증 스위트 (`pytest`, 36/36 PASS)

## ⚙️ 실행 환경 구성
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
> **참고:** `optical_integrator.py` 및 `mtf_psf_analyzer.py` 실행 시 로컬 Windows 환경에 CODE V, RSoft, LightTools 라이선스 및 API 레지스트리 등록이 필요합니다. `dls_vs_adam_demo.py`는 별도 광학 SW 없이 NumPy와 Matplotlib만으로 바로 실행됩니다.

## 🚀 데모 실행 (DLS vs. Adam)
```bash
python src/dls_vs_adam_demo.py
```

## 📌 핵심 비교 요약 (CODE V DLS vs. Deep Learning Adam)
| 비교 축 | CODE V (DLS) | Deep Learning (Adam) |
| :--- | :--- | :--- |
| **파라미터 차원 ($N$)** | 수십 ~ 수백 개 ($10^1 \sim 10^2$) | 수백만 ~ 수천억 개 ($10^7 \sim 10^{11}$) |
| **최적화 방식** | 근사 2차 미분 ($J^T J$ + Damping) | 1차 모멘텀 및 적응형 학습률 |
| **1-Step 연산량** | $O(MN^2 + N^3)$ (행렬 풀이) | $O(N)$ (원소별 벡터 연산) |
| **지형 특성** | 좁고 깊은 협곡 (Narrow Valley) | 넓은 평원 및 안장점 (Saddle Point) |

## 🔗 참고 문헌
- Meiron, J. (1965). *Damped least-squares method for automatic lens design*. JOSA.
- Spencer, G. H. (1963). *A Flexible Automatic Lens Correction Procedure*. Applied Optics.
- Forbes, G. W., & Jones, A. E. (1992). *Global optimization in lens design*. Optics and Photonics News.
- Kidger, M. J. (2004). *Intermediate Optical Design* (Ch. 1 Optimization), SPIE Press.
