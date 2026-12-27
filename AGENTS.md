# Workspace Instructions — Optical Design AI Optimization

이 파일은 **데스크톱 Antigravity(Windows PC)**와 **모바일 Antigravity(Remote Agents 클라우드 샌드박스 / Remote Control)**가 동일한 컨텍스트와 규칙으로 연속 작업을 수행하기 위한 프로젝트 공용 지침입니다.

## 1. PC ↔ 모바일 환경 호환성 원칙
- **플랫폼 격리**: `win32com` / CODE V / RSoft / LightTools COM 연동 코드는 Windows 전용 모듈(`src/optical_integrator.py`, `src/mtf_psf_analyzer.py`, `src/reverse_engineering/codev_trajectory_logger.py`)에만 격리합니다.
- **크로스 플랫폼 코어**: `src/raytracer/`, `src/optimizer/`, `src/reverse_engineering/damping_identifier.py`, `src/ml_optimizer/`, `tests/`는 Windows/Linux/클라우드 샌드박스 어디서나 `pip install -r requirements.txt`만으로 동작해야 합니다.
- **정밀도 원칙**: 모든 광선추적, 야코비안, KKT-DLS 연산은 반드시 `float64`를 사용합니다.

## 2. 불변 버전 문서 이력 관리 (Immutable Versioning)
- `docs/prd/`, `docs/roadmap/`, `docs/discussions/`의 기존 버전 파일(`v1.0.0` 등)은 수정하지 않고 보존합니다.
- 의미 있는 설계 변경이나 새로운 논의 라운드가 생기면 Semantic Versioning(`v1.1.0`, `v1.2.0` 등)으로 새 Markdown/HTML 파일을 생성하고, `docs/index.html`, 해당 `VERSION_HISTORY.md`, `docs/CHANGELOG.md`에 누적 등록합니다.

## 3. 일자별 동기화 프로토콜 (Daily Sync Log)
- 작업이 이루어진 날짜마다 `docs/daily/YYYY-MM-DD.md` (및 요약 링크를 `docs/index.html`에 반영)를 업데이트하여 PC와 모바일 간 작업 컨텍스트를 상호 공유합니다.
- 일자별 로그에는 반드시 다음 4가지를 기록합니다:
  1. **완료된 작업 & 커밋 해시**
  2. **검증 결과** (`pytest` 결과, 주요 수치 메트릭)
  3. **현재 진행 중 / 미해결 이슈**
  4. **다음 세션(PC 또는 모바일)에서 바로 이어갈 액션**
- 작업 단위 완료 시 테스트 통과를 확인한 뒤 GitHub `main` 브랜치에 커밋·푸시하여 모바일 Antigravity가 즉시 최신 상태를 이어받을 수 있게 유지합니다.
