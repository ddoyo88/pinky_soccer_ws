# 문서 색인

이 폴더의 문서를 로보틱스 실전 프로젝트 문서화 가이드의 분류(Notion 4단계 + V&V + 포트폴리오)에 맞춰 묶은 목록입니다. 문서 내용과 위치는 그대로이고, 찾기 쉽게 분류만 했습니다.

| 분류 (가이드) | 무엇을 담나 | 이 프로젝트의 문서 |
|---|---|---|
| **1. 기획 (PRD)** | 해결할 문제, 목표, 범위, 타겟 환경 | [README 1장 요약](../README.md#1-한-줄-요약--시연), [README 2장 경기 규칙](../README.md#경기-규칙) |
| **2. 설계 (Architecture)** | 노드 구성, 토픽/서비스 명세, 배선, TF Tree | [ARCHITECTURE.md](ARCHITECTURE.md) (구조·데이터 흐름), [CODE_GUIDE.md](CODE_GUIDE.md) (파일별 역할·토픽·설정값), [README 2장 토픽·프레임·TF](../README.md#토픽--프레임--tf-공식-핑키와-동일) |
| **3. 의사결정 기록 (Decision Log / ADR)** | 안건 → 결정 → 근거 | [PROJECT_LOG.md](PROJECT_LOG.md) (날짜별 작업·결정 기록), [ARCHITECTURE.md](ARCHITECTURE.md) 1·2장 (로봇은 몸·PC는 머리, 도메인 분리 이유) |
| **4. 기술 검증 (PoC / 실험 일지)** | 가설 → 실험 → 수치 → 결론, 폐기 사유 | [RL_TRAINING.md](RL_TRAINING.md) (강화학습 단계별 설계·시행착오·결과) |
| **5. 검증 (V&V)** | 시험 조건, 통과 기준, 측정 결과, 증빙 | [MATCH_REPORT.md](MATCH_REPORT.md) (시뮬레이션 15세트 반복 시험: 세트별 점수·라인 초과·접촉·AMCL 오차) |
| **6. 트러블슈팅** | 현상 → 원인 → 해결 → 결과 | [MATCH_REPORT.md 2장](MATCH_REPORT.md#2-세트마다-고친-내용), [PROJECT_LOG.md](PROJECT_LOG.md), [README 6장](../README.md#6-troubleshooting--key-issues) |
| **7. 실행·재현 (GitHub)** | 설치, 빌드, 실행 명령 | [README 3~5장](../README.md#3-environment--dependencies) |

## 자료 폴더
- [assets/](assets/): README에 넣는 시연 GIF (`demo_sim_match.gif`: MuJoCo 경기 영상에서 10초 발췌)
