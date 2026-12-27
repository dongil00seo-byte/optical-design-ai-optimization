# Optical Design Integration & Optimization (CODE V · RSoft · LightTools vs. AI)

기하 광학(CODE V), 파동/회절 광학(RSoft), 비순차 시스템 해석(LightTools)의 Python COM 통합 프레임워크와 **광학 최적화(DLS) vs. 딥러닝 최적화(Adam)** 비교 분석 자료를 정리한 저장소입니다.

## 📂 디렉터리 구조
- `docs/`: 버전별 이력 관리 문서 포털 (`vMAJOR.MINOR.PATCH` 불변 아카이빙)
  - `docs/index.html`: PRD · 개발 로드맵 · 기술 논의 HTML 통합 버전 허브
  - `docs/CHANGELOG.md`: 전체 문서 통합 변경 이력
  - `docs/prd/`: PRD 버전별 원본(`PRD_v1.0.0.md`, `PRD_v1.0.0.html`, `VERSION_HISTORY.md`)
  - `docs/roadmap/`: 개발 로드맵 버전별 문서(`ROADMAP_v1.0.0.md`, `ROADMAP_v1.0.0.html`)
  - `docs/discussions/`: 기술 논의 버전별 HTML 스냅샷(`discussion_v1.0.0.html`, `VERSION_HISTORY.md`)
- `assets/`: 6P 스마트폰 카메라 렌즈 기반 AI-광학 통합 최적화 컨셉 일러스트
- `src/`: Python 자동화 및 분석 스크립트 템플릿
  - `optical_integrator.py`: CODE V, RSoft, LightTools COM 객체 연결 및 워크플로우 제어
  - `mtf_psf_analyzer.py`: MTF / PSF 계산 명령 실행 및 결과 파싱 템플릿
  - `dls_vs_adam_demo.py`: Rosenbrock 협곡 함수를 활용한 DLS(Gauss-Newton + Damping) vs. Adam 수렴 경로 비교 데모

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
