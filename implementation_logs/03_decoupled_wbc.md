# 3. Decoupled WBC

[← 목차](README.md)

## 구조

- GR00T-WholeBodyControl의 decoupled WBC는 다리 정책(균형)과 상체 PD 제어로 나뉩니다.
- g1d_draw는 ROS 2 토픽 `ControlPolicy/upper_body_pose`로 상체 28관절 목표(팔 14 + 손 14)를 보냅니다. WBC가 모든 모터 명령을 냅니다(`skills/g1d_draw/src/g1_wbc.py`).
- 목표에는 `time.monotonic()` 시각이 붙습니다. 그래서 g1d_draw와 WBC는 같은 컴퓨터에서 돌아야 합니다.

## 보완한 것

| 문제 | 조치 |
|---|---|
| WBC는 팔에 중력 토크를 주지 않아 팔이 처짐 | 목표를 중력 토크 / kp만큼 옮김 |
| 약한 팔 게인(kp 100/100/40/40/20/20/20)이 공구에 3–4 mm 고정 오차를 남김 | 느린 적분(trim)으로 제거. 빠른 이동과 터치 중에는 멈춤 |
| 넘겨받을 때 팔이 최대 0.02 rad 튐 | WBC가 지금 내는 팔 명령(`rt/lowcmd`, 읽기만)에서 출발. 넘겨받을 때 목표 변화 0 rad |
| 허리를 상체에 주면 흔들림이 3배 | `enable_waist=False`(허리는 다리 쪽이 고정) |
| 서 있는 로봇이 바닥 위에서 움직임(밴드를 풀면 14–25 cm 이동, 첫 1분 동안 10° 회전) | 몸통 추적([2장](02_g1_edu_standing_pen.md)), 로봇이 멈춘 뒤 책상 배치 |

## 결과

| 실행 | 결과 | 판정 |
|---|---|---|
| 서서 그리기, 태그 추적, 시작 자세 = WBC 기본(팔뚝 수평) | 커버리지 100%, 넘침 3.5 mm. 책상이 배치보다 10 mm 낮아도 터치로 찾음. 이후 전체 순서 실행: 96.2%, 3.7 mm | 통과 |
| 전체 11단계 순서, 차렷 자세에서 시작 | 최소 커버리지 95.7%, 넘침 3.6 mm, 펜 높이 떨림 p95 0.75 mm, 스프링 최대 9.4 mm(여유 5.6 mm). 넘어짐 없음 | 품질 통과 |
| 같은 실행의 단계 전환 속도 | 팔 올리기 0.066, 팔 내리기 0.157 rad/s/샘플(기준 0.05). 차렷 자세에서 손이 몸에 닿는 것으로 추정 | 미달 |
| 책상 높이 측정 (4점) | +0.6, −0.2, +1.2, +0.5 mm | 통과 |
| 몸통 추적 없이 | 계획 2 mm 안 잉크 42% | 실패(추적이 필요) |

<p>
<img src="assets/03_wbc_canvas.png" width="49%" alt="Decoupled WBC로 서서 그린 그림">
<img src="assets/03_wbc_scene.png" width="49%" alt="그린 뒤의 장면">
</p>

![Decoupled WBC 전체 순서 (12배속)](assets/03_wbc_sequence.gif)

[전체 영상 (MP4, 6배속)](assets/03_wbc_full_sequence.mp4)

## 로봇 PC에서 실행할 수 없음

- 공식 배포 이미지 `nvgear/gr00t_wbc`와 그 바탕 이미지 `nvgear/ros-2`는 x86(amd64) 전용입니다. 로봇 PC(Jetson Orin, aarch64)에서는 돌지 않습니다.
- 공식 문서도 외부 PC를 로봇망(192.168.123.x)에 연결하는 구성입니다.
- 사용자 요구는 이동성입니다(외부 PC 불가). 그래서 로봇 PC에서 직접 돌리는 작업을 [이슈 #30](https://github.com/caisarl76/GR00T-WholeBodyControl/issues/30)으로 등록했습니다.
  - aarch64 + Python 3.10용 휠 확인: pin, coal, eigenpy, opencv, pyzmq.
  - `cyclonedds` 0.10.2는 휠이 없어 C 라이브러리부터 소스 빌드해야 합니다.

## 공식 MuJoCo 실행에서 확인한 것

- 서버에서 공식 시뮬레이션을 돌리면 뷰어가 검은 화면이었습니다.
  - 원인: `run_docker.sh`가 하이브리드 GPU를 찾을 때 `lspci`에서 "3d" 글자를 찾습니다. 그런데 SATA 컨트롤러 이름(`Device 43d2`)에 "3d"가 들어 있어서, 내장 GPU가 있는 것으로 오인하고 `__NV_PRIME_RENDER_OFFLOAD=1`을 켰습니다. 그래서 화면이 없는 두 번째 GPU에서 그렸습니다.
  - 해결: 컨테이너 안에서 `export __NV_PRIME_RENDER_OFFLOAD=0`.
- 공식 정책을 시작하면 팔이 팔꿈치를 굽혀 팔뚝을 수평으로 만드는 것을 사용자가 확인했습니다.

## 남은 것

- 로봇 PC에서의 실행(#30), 그다음 로봇 PC의 타이밍(g1d_draw 동시 실행 포함)으로 펜 떨림 0.4–0.75 mm가 유지되는지 확인.
- 차렷 자세에서 시작할 때의 단계 전환 튐(손과 몸의 접촉).
