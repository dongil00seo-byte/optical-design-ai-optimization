# 논의 기록 버전 이력 (Discussion Version History)

본 문서는 프로젝트의 주요 기술 논의 및 의사결정 내역을 HTML 스냅샷으로 아카이빙한 이력을 관리합니다.

## 버전 관리 규칙
- 각 주요 논의 라운드 또는 실험 결과 리뷰마다 새로운 버전 파일(`discussion_v1.1.0.html`, `discussion_v1.2.0.html` 등)을 생성합니다.
- 이전 버전 HTML 파일은 수정하지 않고 보존하여 의사결정 흐름과 기술 진화 과정을 그대로 추적할 수 있게 유지합니다.

---

## 논의 버전 목록

| 버전 | 일자 | 세션 주제 | 주요 의사결정 및 산출물 | 링크 |
| :--- | :--- | :--- | :--- | :--- |
| **`v1.2.0`** | 2026-12-31 | 3차 기술 리뷰: 오픈소스 광선추적(Optiland·SciPy) DLS 역공학 & 다중 솔버 벤치마크 | Optiland 0.7.0 KKT-DLS 화이트박스 교차검증(코사인 `0.9999`, `λ` 오차 `0.08%`), 감쇠 유형 자동 판별, 대칭 단체-제약 NNLS Merit 가중치 복원(WTF `5.19%`), Mobile 6P `0.84 um` 원인 해부(Trust-Region + SOC) | [discussion_v1.2.0.html](./discussion_v1.2.0.html) |
| `v1.1.0` | 2026-12-27 | 2차 기술 리뷰: Phase 1–3 실증 결과 & 역공학 인사이트 | Forward-Mode AD+IFT 9.12x 가속, Maratos 보정 6P `3.70 um` 달성, 3대 역공학 실험 코사인 `0.9975~1.0000` 및 4개 변수군 가중치 복원 검증, Phase 4 착수 합의 | [discussion_v1.1.0.html](./discussion_v1.1.0.html) |
| `v1.0.0` | 2026-12-27 | 1차 킥오프: CODE V 역공학, KKT-DLS 재현, ML/DL 개선, 모바일 Antigravity 워크플로우 | System ID 역공학 채택, 미분 광학 + KKT-DLS 아키텍처 합의, ML 4대 트랙 정의, PC-모바일 하이브리드 전략 및 버전 관리 체계 수립 | [discussion_v1.0.0.html](./discussion_v1.0.0.html) |
