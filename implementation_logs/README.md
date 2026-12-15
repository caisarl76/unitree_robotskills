# 구현 일지: G1 볼펜 그림 (`skills/g1d_draw`)

기간: 2026-12-04 ~ 2026-12-15. 대상: 그림 스킬 `skills/g1d_draw`.

이 기간의 모든 결과는 MuJoCo 시뮬레이션에서 측정했습니다. 실기체 동작 시험은 아직 하지 않았습니다. 로봇 PC에서 확인한 것은 카메라 영상뿐입니다(읽기만 함). 수치는 실행 기록(`reproduction_report.json`, `trace.csv`)에서 옮겼습니다.

## 결론

![Decoupled WBC, SONIC 13.5 mm/s, SONIC 5 mm/s로 그린 같은 그림](assets/04_canvas_compare.png)

같은 그림을 서 있는 G1 Edu가 볼펜으로 그린 결과입니다. 왼쪽부터 Decoupled WBC, GEAR-SONIC(13.5 mm/s), GEAR-SONIC(5 mm/s)입니다. 시뮬레이션에서 정밀 드로잉 기준을 통과한 것은 Decoupled WBC뿐입니다.

| 일지 | 내용 | 결과 |
|---|---|---|
| [1. G1-D 결과 재현](01_g1d_simulation_reproduction.md) | 고정 베이스 G1-D, 붓과 볼펜 | 통과. 붓: 커버리지 100%, 넘침 1.0 mm. 원인을 찾은 버그 3건 수정 |
| [2. G1 Edu 적용](02_g1_edu_standing_pen.md) | Dex3 손, 볼펜, 서서 그리기 | 11단계 작업 순서, 터치로 책상 높이 측정, A4 태그 몸통 추적 구현 |
| [3. Decoupled WBC](03_decoupled_wbc.md) | GR00T 다리 정책 + 팔 PD | 전체 순서 통과: 최소 커버리지 95.7%, 넘침 3.6 mm. 로봇 PC(aarch64)에서는 공식 이미지가 돌지 않음 |
| [4. GEAR-SONIC](04_gear_sonic.md) | 팔 직접 제어 패치 | 전체 순서 완주, 넘어짐 없음. 하지만 몸통 흔들림으로 선이 물결침. 5 mm/s에서도 넘침 6.2 mm → Decoupled WBC로 전환 결정 |

## 합격 기준 (전 기간 공통)

- 모든 획이 계획한 선에서 2 mm 안의 잉크로 덮일 것. 고정 베이스는 90% 이상, 서 있는 로봇은 95% 이상.
- 계획에서 4 mm 넘게 벗어난 잉크가 없을 것(넘침 ≤ 4 mm).
- 실시간(1.0배)으로 실행할 것.
- 서 있는 로봇은 단계 사이에 팔이 튀지 않을 것. 기준은 20 ms 샘플 사이 관절 속도 변화 0.05 rad/s 이하.

## 관련 이슈

- [GR00T-WholeBodyControl #29](https://github.com/caisarl76/GR00T-WholeBodyControl/issues/29): SONIC `--direct-arms`에서 팔이 천천히 움직일 때 몸통이 흔들림
- [GR00T-WholeBodyControl #30](https://github.com/caisarl76/GR00T-WholeBodyControl/issues/30): Decoupled WBC를 G1 로봇 PC(Jetson Orin, aarch64)에서 실행

## 다음 단계

1. Decoupled WBC를 로봇 PC에서 실행합니다(#30). CycloneDDS 소스 빌드, 제어 루프에 필요한 것만 설치합니다. 그다음 로봇 PC의 sim 모드에서 루프 주기와 떨림을 측정하고, 같은 펜 실험을 반복합니다.
2. 실기체 단계 시험을 합니다(리뷰 R0–R9). 상태 수신 → 장애 주입 → 정지 수단 확인 → 기립 → 팔 넘겨받기 → 공중 팔 동작 → 펜 파지 → 책상 위 비접촉 → 제한 접촉 → 점·선·도형 순서입니다.
3. 남은 위험:
   - 실제 카메라용 태그 추적 노드가 아직 없습니다.
   - 시뮬레이션은 펜을 손에 고정합니다. 실제 파지의 미끄러짐은 검증하지 않았습니다.
   - 차렷 자세에서 손이 몸에 닿아 단계 전환 때 팔이 튑니다.
   - 통신 장애 대응은 아직 장애를 넣어 시험하지 않았습니다.

## 파일

`assets/`의 GIF는 짧은 미리보기입니다(10 fps). 전체 영상은 같은 이름의 MP4입니다(640 px로 줄임).
