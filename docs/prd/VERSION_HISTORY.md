# PRD 버전 변경 이력 (PRD Version History)

본 문서는 프로젝트 **Product Requirements Document (PRD)**의 모든 버전을 추적합니다.

## 버전 관리 규칙 (Semantic Versioning)
- **MAJOR (`vX.0.0`)**: 제품 비전, 핵심 최적화 패러다임, 시스템 아키텍처의 근본적 변경
- **MINOR (`v1.X.0`)**: 신규 기능 요구사항(FR) 추가, 역공학 실험 결과 반영에 따른 스펙 고도화
- **PATCH (`v1.0.X`)**: KPI 수치 보정, 표현 명확화, 오타 수정
- **불변 아카이빙 원칙**: 기존 버전 파일(`PRD_v1.0.0.*`)은 수정하지 않고 유지하며, 개정 시 새 버전 파일(`PRD_v1.1.0.*` 등)을 추가합니다.

---

## 버전 목록

| 버전 | 일자 | 상태 | 주요 변경 내역 | 파일 링크 |
| :--- | :--- | :--- | :--- | :--- |
| **`v2.1.0`** | 2027-01-01 | **Active (Latest)** | Phase 3B 오픈소스 역공학 확장: Optiland 0.7.0 KKT-DLS 화이트박스 교차검증, 감쇠 구조 자동 판별(마진 98.4%), KKT-Projected NNLS 미지 Merit 가중치 복원(WTF 오차 5.19%), 다중 솔버 벤치마크(6P `0.84 μm`) 반영 | [PRD_v2.1.0.md](./PRD_v2.1.0.md) · [PRD_v2.1.0.html](./PRD_v2.1.0.html) |
| `v2.0.0` | 2027-01-01 | Archived | 차세대 Major 확장안 제정: 자유곡면(XY Poly/Zernike/Forbes Q + 3D Tilt/Decenter), 편광·다층 박막 3D P-Matrix & Vector PSF/MTF, 공차 민감도·AA 보상기·As-Built MTF 동시 최적화, 상용 SW Closed-Loop 교차 검증 및 Phase 6–9 마일스톤 | [PRD_v2.0.0.md](./PRD_v2.0.0.md) · [PRD_v2.0.0.html](./PRD_v2.0.0.html) |
| `v1.2.0` | 2026-12-31 | Archived (v1.x Final) | Phase 4 AI/ML 최적화 엔진 구현 및 검증 결과 반영: L2O-DLS(Mobile 6P `2.83 μm`, 사이클 34.3~66.7% 단축), 조건부 CVAE(무작위 대비 Merit 33.4배 우위), 미분 가능 FFT PSF/MTF(그래디언트 오차 `6.135e-07`), 멀티피직스 Surrogate 및 Hybrid Pipeline | [PRD_v1.2.0.md](./PRD_v1.2.0.md) · [PRD_v1.2.0.html](./PRD_v1.2.0.html) |
| `v1.1.0` | 2026-12-27 | Archived | Phase 1–3 실측 결과 반영: Forward-Mode AD+IFT 코어 확정, SVD KKT-DLS Maratos 보정 명문화, 3대 역공학 실험(코사인 `0.9975~1.0000`, 4개 변수군 가중치 정확 복원) 반영 및 Phase 4 L2O 스펙 구체화 | [PRD_v1.1.0.md](./PRD_v1.1.0.md) · [PRD_v1.1.0.html](./PRD_v1.1.0.html) |
| `v1.0.0` | 2026-12-27 | Archived (Baseline) | 초기 PRD 작성: CODE V 역공학(System ID), 미분 광선추적기, KKT-DLS 재현, ML/DL 개선 요구사항, KPI 및 모바일/클라우드 분리 아키텍처 정의 | [PRD_v1.0.0.md](./PRD_v1.0.0.md) · [PRD_v1.0.0.html](./PRD_v1.0.0.html) |
