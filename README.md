# finger_laser

노트북 웹캠으로 검지 끝을 찾아, 발표 슬라이드 위에 레이저 포인터 같은 빨간 점을 띄우는 영상처리 팀 프로젝트.

- 핵심인 손끝 검출은 고전 영상처리(피부색 히스토그램, 배경 차분, 모폴로지, 윤곽/볼록 껍질)로 **numpy 직접 구현**했다(`pointer/`).
- OpenCV는 입출력(카메라, 화면 표시)과 테스트의 정답 비교에만 쓴다. MediaPipe는 비교용 베이스라인이다(`baseline/`).

## 설치 (Windows)

공식 Python 3.11을 쓴다. conda 파이썬으로 만든 가상환경에서는 PySide6가 DLL 에러로 안 열린다.

```bash
git clone https://github.com/kdmin3318/finger_laser.git
cd finger_laser
py -3.11 -m venv .venv
source .venv/Scripts/activate          # Git Bash
# .\.venv\Scripts\Activate.ps1         # PowerShell
pip install -r requirements.txt
```

손 추적 모델(약 7.8MB)은 저장소에 없으니 따로 받아 `models/` 에 둔다.

```bash
mkdir -p models
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## 실행

저장소 폴더에서 `python -m` 으로 실행한다. Git Bash에서는 Ctrl+C가 먹히도록 앞에 `winpty`를 붙인다.

```bash
winpty python -m apps.debug_view                      # 단계별 중간 결과를 보며 튜닝(4분할 창)
winpty python -m apps.overlay                         # 레이저 포인터 (직접 구현 검출기)
winpty python -m apps.overlay --detector mediapipe    # 레이저 포인터 (MediaPipe 비교용)
winpty python -m apps.mediapipe_demo                  # MediaPipe 데모(웹캠 창)
python -m pytest -q                                   # 테스트
winpty python -m apps.check_session                   # 안내형 점검: 지시대로 동작하면 MediaPipe와 비교해 채점, 영상 녹화
python -m apps.replay_eval data/session_<시각>        # 녹화한 점검 세션으로 설정별 비교(재현율, 오검출, 손끝 오차)
```

**자세와 위치**: 오른손을 **얼굴 오른쪽 옆**(미리보기 오른쪽의 회색 띠)에 두고, **검지 하나만 세우고 손바닥이 카메라를 향하게** 한다. 노트북 웹캠은 얼굴이 가운데를 차지해서, 손 찾는 영역에서 얼굴을 빼야 오검출이 없다.

**직접 구현 검출기 준비 순서** (debug_view, overlay 공통. 창을 클릭해 선택한 뒤 키 입력)
1. 손을 화면 밖으로 빼고 `b` → 배경 저장(약 1초)
2. 손바닥을 하늘색 상자에 대고 `s` → 피부색 저장(`data/skin_hist.npy`, 다음 실행 때 자동으로 불러옴)
3. 검지 하나만 세워서 회색 띠 안에서 움직이기. 손끝 점이 진한 빨강이면 "검지 하나"로 인식된 것

배경을 저장하지 않으면 얼굴이나 몸도 피부로 잡혀 오검출이 많다. 조명이나 자리가 바뀌면 `b`, `s` 를 다시 한다.

**9점 캘리브레이션** (`apps.overlay`, 레이저 위치를 실제로 가리킨 곳에 맞추기)
1. `b`, `s` 를 끝낸 뒤 컨트롤 창에서 `c`
2. 화면에 표적이 하나씩 뜬다. 검지로 빨간 점을 가리키고 1초 멈추면 초록 링이 차면서 다음 표적으로 넘어간다(9개, 약 15초)
3. 끝나면 `data/calibration.json` 에 저장된다. 레이저 모드는 다음 실행 때 자동으로 불러오고, 마우스 모드는 `--use-calibration`으로 선택한다. 미리보기의 초록 테두리가 화면 전체에 대응되는 손 영역이다
4. 자리나 카메라 각도가 바뀌면 다시 `c`. `x` 는 캘리브레이션을 지우고 노란 사각형 방식으로 돌아간다. 진행 중 `ESC` 는 취소

| 앱 | 키 |
|---|---|
| `apps.debug_view` | `b` 배경, `c` 배경 지우기, `s` 피부색, `[` `]` 피부 임계값, `m` MediaPipe 비교(파란 원), `r` 녹화(`data/`), `w` 화면 저장, `q` 종료 |
| `apps.overlay` | `b` 배경, `s` 피부색, `c` 캘리브레이션, `x` 캘리브레이션 지우기, `Space` 레이저 켜기/끄기, `g` 검지 조건 켜기/끄기, `p` 미리보기, `q` 종료 |

`apps.overlay` 옵션:
- `--screen 1`: 두 번째 모니터(프로젝터 확장 화면)에 띄우기
- `--roi X0 Y0 X1 Y1`: 화면 전체에 대응시킬 카메라 영역(0~1 비율). 마우스 기본은 `0 0 1 1`, 레이저 기본은 `0.66 0.12 0.94 0.47`. 미리보기의 노란 사각형
- `--region X0 Y0 X1 Y1`: 손을 찾는 카메라 영역(회색 사각형). 얼굴이 빠지게 잡을수록 오검출이 준다
- `--no-gate`: 검지 하나 조건 없이 손끝이 보이면 항상 표시

## 선택적 하이브리드 추적 및 마우스 제어

기존 실행 명령과 기본 `classic` 모드는 그대로 유지한다. 하이브리드 모드에는 위 설치 절차의
`models/hand_landmarker.task`가 필요하다. 모델 파일은 자동 다운로드하지 않는다.

```bash
python -m apps.overlay --detector hybrid          # 레이저만 사용
python -m apps.overlay --detector hybrid --mouse  # Windows 커서 이동 + 좌/우클릭
```

캘리브레이션 없이 다음 명령으로 시작할 수 있다.

```bash
python -m apps.overlay --detector hybrid --mouse --debug-tracking
```

마우스 기본값은 전체 카메라 영역을 화면에 대응시키고 기존 `data/calibration.json`을 읽지 않는다.
저장 파일은 보존한다. 예전 테스트의 좁은 오른쪽 ROI나 저장 보정이 새 환경에 적용되는 것을 막는다.
이전 보정을 사용하려면 `--use-calibration`, 손의 작은 이동 범위를 화면 전체에 대응시키려면
`--roi X0 Y0 X1 Y1`을 추가한다. 실행 중 `c`로 새 보정을 완료하면 그 실행에는 즉시 적용된다.
`--debug-tracking`의 `Calibration` 로그에서 활성 여부와 실제 ROI를 확인할 수 있다.

`b` 배경 저장, `s` 피부색 샘플, `c` 캘리브레이션은 하이브리드에서도 동일하게 사용한다.
NumPy 피부색·배경 차분·모폴로지·윤곽 처리를 계속 실행하며 Classic이 검지 하나로 판정한 경우에만
MediaPipe 검지와 가까운 윤곽을 결합한다. Classic의 손가락 판정이 모호하면 MediaPipe 위치를 사용한다.
Classic의 탐색 영역(`--region`)으로 전체 프레임의 유효한 MediaPipe 관측을 자르지 않는다.
랜드마크가 잠깐 없으면 직전에 같은 검지로 확인된 Classic 좌표의 연속 변위로 이동을
이어가되 클릭 판정은 취소한다. 연결할 수 있는 Classic 관측도 없으면 짧게 위치를 유지한 뒤
추적 손실로 표시한다. 새로 나타난 무관한 Classic 좌표로 마우스를 옮기지 않는다.
검지 굽힘은 관절 각도와 손목 기준 거리로 구분하며, 큰 단발성 좌표 튐은 다음 관측으로 확인한다.
`pointer/`의 기존 알고리즘과 `Tracker.latest()`의 반환 형식은 변경하지 않았다.

`--mouse`를 지정하면 마우스 제어가 켜진 상태로 시작한다. 약지·소지를 접고 다음처럼 사용한다.

| 동작 | 준비 자세와 제스처 |
|---|---|
| 커서 이동 | 검지 위치 추적. 다른 손가락 자세와 일시적인 각도 불확실성은 클릭 준비와 별도로 처리 |
| 좌클릭 | 검지만 편 상태를 0.18초 이상 유지한 뒤 검지를 굽혀 0.12초 이상 유지 |
| 우클릭 | 검지·중지를 편 상태를 0.18초 이상 유지한 뒤, 검지는 편 채 중지만 굽혀 0.12초 이상 유지 |
| 일시정지/재개 | 컨트롤 창을 선택한 상태에서 `m` |

최근 220ms의 관절 각도·길이·MCP 기준 상대 손끝 이동·표시 좌표를 버퍼에 보관한다.
준비 시작 시의 단일 각도 대신 최근 안정 구간과 연속 각도·손끝 길이 비율 하강으로 초기 굽힘을 감지해,
굽힘 직전의 표시 좌표를 확정한다. 굽히는 동안 커서와 레이저를 그 좌표에 함께 고정하며 저장 위치에서
한 번만 클릭한다. 우클릭 준비 중 검지까지 굽히면 클릭을 취소한다. 다시 원래 준비 자세로
돌아와 0.09초 안정된 뒤 추적을 재개한다. 클릭 간 최소 간격은 0.45초다.
불확실한 자세나 짧은 검출 실패가 클릭 도중 발생해도 고정 위치를 유지하고 대기 중 클릭은 취소한다.
실제 손실 뒤에는 새 준비 자세가 필요하다.
손실·오래된 프레임·캘리브레이션·레이저 끄기(`Space`)는 대기 중인 클릭을 취소한다.
`g`의 검지 조건 토글은 레이저 표시에만 적용하며 마우스의 준비 자세 조건은 유지한다.
화면 좌표에는 기존 ROI/캘리브레이션과 선택 모니터의 전역 위치를 적용한다.
클릭은 별도 `hybrid/windows_mouse.py`의 Windows SendInput 백엔드를 통해 전달한다.

마우스 모드는 커서와 레이저에 하나의 출력 좌표를 사용한다. 카메라 샘플 사이를 UI 주기로
최대 40ms 동안 보간하고, 클릭·손실 뒤 복귀 시에만 이동을 초당 2400 논리 픽셀 이내로 제한한다.
정상 이동에는 이 복귀 속도 제한을 적용하지 않는다.
레이저에 기존 1€ 필터와 스프링 평활을 다시 적용하지 않아 중복 지연을 피한다.
`transition` 각도만으로 유효한 위치 관측을 버리지 않지만 불확실한 클릭 준비는 취소한다.
기존 classic 및 마우스를 사용하지 않는 레이저의 필터 동작은 유지한다.

새 구현은 `hybrid/`에 모았고 기존 앱에는 실행 옵션·관측 결과 전달·UI 연결만 추가했다.
한글 Windows 경로에서 모델을 읽을 수 있도록 기존 MediaPipe 로더는 파일 바이트를 전달한다.
구현 시 참고한 API는 [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)와
[Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput)이다.

검증은 기존처럼 `python -m pytest -q`로 실행한다. 추가 테스트는 모델 파일·웹캠 없이
결합·추적·굽힘 상태·Qt 연결·좌표 변환·저장 및 입력 실패 처리를 검증한다.
마우스 백엔드는 테스트에서 대체하므로 실제 커서 이동이나 클릭을 발생시키지 않는다.
가상환경(`.venv/`), 다운로드 모델(`models/*.task`), 개인 데이터(`data/`)는 기존 Git 제외 규칙을 유지한다.

### 끊김 원인과 성능 확인

이전 구현은 `extended` 자세를 벗어나면 이동을 중단했고, 랜드마크가 한 프레임 없으면
마우스 필터와 제스처를 초기화했다. 또한 굽힘 판정보다 이동을 먼저 실행하고 커서와 레이저를
별도로 평활 처리해, 초기 굽힘과 추적 복귀 때 좌표 차이가 발생했다.
현재는 위치 추적의 신뢰도와 클릭 자세의 신뢰도를 분리하고, 짧은 실패·연속 Classic 대체 추적·
실제 손실을 구분한다. 검출기 전환에서는 결합 보정량만 완만하게 바꾼다.

```bash
python -m apps.overlay --detector hybrid --mouse --debug-tracking
python -m apps.benchmark_hybrid --image data/frame.png --frames 120 --preview --output data/perf.json
```

첫 명령은 실제 실행 중 처리 완료한 카메라 프레임의 FPS, Classic/MediaPipe/결합/미리보기 시간,
카메라 읽기 대기 시간, 프레임 지연, 검출기 선택과 전환 횟수, 손실·복귀, 클릭 상태·횟수·좌표를
컨트롤 창과 1초 간격 터미널 로그에 표시한다. 프레임 지연은 Python의 카메라 읽기 완료부터
결과 게시까지의 시간이며 장치 내부 버퍼 대기 시간은 포함하지 않는다. 진단 기능은 기본으로 꺼져 있다.
두 번째 명령의 `data/frame.png`에는 측정하려는 이미지를 준비한다. 웹캠이나 OS 마우스 입력 없이
동일 이미지를 반복 처리하므로 측정한 처리량은 실제 웹캠 FPS와 구분해야 한다.

2026-11-24 로컬 1280×720 이미지, 준비 10회 후 120회 및 미리보기 생성 포함 측정 예시는 다음과 같다.

| 처리 단계 | 중앙값(ms) | p95(ms) |
|---|---:|---:|
| Classic 전체 | 6.5 | 23.7 |
| MediaPipe 전체 | 11.8 | 43.3 |
| 결합 | 0.2 | 0.5 |
| 미리보기 생성 | 3.6 | 11.5 |
| 전체 처리 | 21.6 | 76.9 |

이 실행의 평균 처리량은 24.6 FPS였다. MediaPipe 추론과 긴 처리 프레임이 주요 지연 항목이었고,
별도 분리 측정의 RGB 변환 중앙값은 약 0.5ms였다. 실행 부하에 따른 변동이 커서 위 수치를
이전 버전 대비 속도 향상이나 웹캠 FPS로 해석하지 않는다. NumPy 알고리즘이나 MediaPipe 입력
해상도를 바꾸는 대신, 단계별 측정과 카메라 샘플 사이의 이동 연속성을 우선 수정했다.

자동 테스트는 초기 91개가 통과하는 것을 먼저 확인한 뒤, 새 우클릭 사양에 해당하는 기대값을
조정하고 좌표 고정·복귀·검출기 전환·불확실 자세·손실·클릭 횟수·FPS 계측 테스트를 추가했다.
실제 웹캠에서는 다음을 별도로 확인해야 한다.

1. 빈 문서나 테스트 화면에서 좌클릭/우클릭이 각각 한 번 발생하고 `last_click` 좌표가 고정되는지 확인한다.
2. 굽힘 동안 커서와 레이저가 겹쳐 고정되고, 손가락을 편 뒤 급격한 좌표 이동 없이 재개되는지 확인한다.
3. 느린 이동·빠른 이동·손 회전·짧은 가림·화면 밖 손실 후 복귀를 확인한다. 불확실 자세와 손실 중 클릭 횟수가 증가하면 안 된다.
4. 실제 카메라 FPS와 p95 지연, `source`/`hand`/`motion`/`click` 상태를 함께 확인한다.

### 구석 고정·늦은 클릭의 재현 기록

예전 마우스 기본 ROI `(0.66, 0.12, 0.94, 0.47)` 밖인 카메라 좌표 `(0.97, 0.70)`을 이전 화면 변환은
1440×900 화면의 끝으로 clamp했다. 이 위치를 클릭 고정 좌표로 사용하면 구석에 고정될 수 있었다.
마우스 변환은 이제 ROI 밖·잘못된 정규화 좌표·보정 행렬의 발산 결과를 거절한다. 정상적인 화면
경계의 1픽셀 차이만 처리하며, 거절된 검출을 화면 끝으로 강제 이동시키지 않는다.
유효하지 않은 보정 파일은 로드하지 않고, 새 보정에는 카메라 크기와 좌표계를 함께 기록한다.

클릭 위치의 재현 입력은 준비 각도 156° → 완전히 편 180° → 천천히 굽힘이다.
기존 단일 기준 각도는 156°에 남아 굽힘 도중 `stable_position`을 덮어썼다.
아래 수치는 실제 웹캠 녹화가 아닌 같은 합성 관측 시퀀스를 수정 전(`7acd11f`)과 수정 후에 재생한 결과다.

| 재현 사례 | 이전 결과 | 수정 후 결과 |
|---|---|---|
| 좌클릭, 굽힘 전 `(500,400)` | 접는 중 위치 `(620,496)`에서 클릭 | `(500,400)`에서 1회 클릭 |
| 우클릭, 굽힘 전 `(500,400)` | 접는 중 위치 `(620,496)`에서 클릭 | `(500,400)`에서 1회 클릭 |
| 좁은 ROI를 명시한 경우의 ROI 밖 `(0.97,0.70)` | `(1439,899)`로 이동 | 마지막 유효 좌표 유지, `outside_roi` 기록 |

좌우 반전은 Tracker에서 한 번 적용하며 두 검출기는 동일한 프레임을 받는다. Classic의 처리 픽셀은
crop 원점과 scale을 적용해 전체 프레임의 정규화 좌표로 변환한 뒤 MediaPipe 좌표와 비교한다.
Qt 화면·커서 좌표는 논리 픽셀로 통일하고, DPR을 중복 곱하지 않는다. 커서 출력에는 선택한
QScreen을 명시한다. DPI와 여러 화면의 좌표 정의는 [Qt High DPI 문서](https://doc.qt.io/qt-6/highdpi.html)를 따른다.

실제 환경의 순간적인 문제는 1초 요약 로그 대신 다음 JSONL 기록으로 확인한다.

```bash
python -m apps.overlay --detector hybrid --mouse --trace-tracking data/cursor_trace.jsonl
python -m apps.replay_tracking data/cursor_trace.jsonl
```

`--trace-tracking`은 기본으로 꺼져 있다. 지정하면 영상 없이 UI 갱신마다 다음을 기록한다.

| 항목 | 기록 필드 |
|---|---|
| 원시 좌표와 선택 결과 | `sample.raw_classic`, `raw_mediapipe`, `fused_tip`, `tip`, `source`, `status`, `rejection` |
| 카메라 해상도·처리 시간 | `sample.frame_size`, `sample.timings`, `sample.timestamp`, `now` |
| ROI·보정·화면 좌표계 | `mapping`, `projection.valid`, `projection.reason`, `projection.local`, `projection.screen` |
| 굽힘 시작과 클릭 위치 | `mouse.history`, `mouse.onset`, `mouse.anchor`, `mouse.clicked_at`, `mouse.counts` |
| 최종 출력과 DPI 확인 | `mouse.screen`, 세션의 `screen_dpr`/화면 목록, `observed_cursor.qt_logical`/`windows_physical` |

파일은 세션 단위로 덧붙이며 재생 도구는 마지막 세션을 사용한다. 재생은 기록된 관절·좌표로
마우스 상태 머신과 화면 변환을 다시 실행하며, 영상 검출기나 OS 입력을 실행하지 않는다.
`frames`는 UI 기록 수이고 `camera_samples`는 고유 카메라 표본 수다.
기록에는 UI 보간 중인 좌표도 포함하므로 굽힘 직전 실제 표시 좌표를 확인할 수 있다.

전체 카메라 범위와 보정 미사용을 명시해 기록하려면 다음 명령을 사용한다(현재 마우스 기본값과 동일).

```bash
python -m apps.overlay --detector hybrid --mouse --roi 0 0 1 1 --ignore-calibration --trace-tracking data/cursor_fullframe.jsonl
```

`--ignore-calibration`은 저장된 보정 파일을 삭제하지 않는다. 명시한 ROI 밖에서 움직이면
`outside_roi`가 발생하므로 실제 사용할 손의 영역에 맞게 `--roi`를 설정한다. 보정 행렬의 문제는
`outside_calibrated_screen`/`homography_horizon`, 카메라 종횡비 변경은
`calibration_camera_aspect_changed`로 구분한다. 이전 보정에 카메라 크기 정보가 없으면 종횡비
일치를 확인할 수 없으므로 기록과 보정 미사용 실행을 비교한다.

로컬 재현 로그와 `data/regression_evidence.json`은 Git에서 제외된다. 회귀 테스트는 코드에
동일 관측 시퀀스를 포함하므로 이 데이터 파일 없이 실행할 수 있다. 실제 모델·정지 손 이미지에서
Classic의 잘못된 좌표 대신 MediaPipe 좌표를 채택하는 것을 추가 확인했다. 이번 실행 환경에서는
MSMF/DirectShow 모두 카메라 0을 열지 못했으므로, 실제 손의 굽힘·빠른 이동·DPI별 클릭 응답은
웹캠 기록으로 별도 확인해야 한다. 자동 테스트 통과를 실제 웹캠 문제 해결 확인으로 대신하지 않는다.

### Windows DPI와 논리·물리 좌표

좌표 전달 경로는 `카메라 정규화 → Qt 화면 내부 논리 좌표 → Qt 전역 논리 좌표 → QCursor → Windows 물리 좌표`다.
`QScreen.geometry()`와 오버레이·클릭 고정 좌표는 모두 Qt 논리 픽셀을 사용한다.
`WindowsMouseBackend.move_to()`는 선택한 QScreen과 논리 좌표를 `QCursor.setPos()`에 전달한다.
DPR 적용은 Qt가 수행한다. 호출 전에 x/y를 다시 DPR로 곱하면 이중 배율이 된다.
Windows SendInput에는 버튼 down/up만 전달하며 MOVE/ABSOLUTE 좌표 플래그는 사용하지 않는다.
카메라 프레임 크기는 화면 DPI와 독립적이며 검출 좌표는 실제 `frame.shape`로 정규화한다.

Qt 6는 기본으로 Per-Monitor V2를 사용한다. 이번 점검에서는 Python 시작·OpenCV/PySide6 import
후에는 Unaware, QApplication 생성 후에는 프로세스와 GUI 스레드가 모두 Per-Monitor V2인 것을 확인했다.
초기화 전에 `PassThrough` 반올림 정책을 지정해 125%·150% 소수 배율을 유지한다.
명시적인 `QT_SCALE_FACTOR_ROUNDING_POLICY` 환경 설정이나 이미 생성된 Qt 앱의 정책은 보존한다.
이미 UI가 생성된 뒤 Windows 프로세스 DPI 설정을 다시 변경하지 않는다.
참고: [Qt High DPI](https://doc.qt.io/qt-6/highdpi.html),
[Windows DPI Awareness 설정 시점](https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setprocessdpiawarenesscontext).

`--debug-tracking` 실행 시작 시 DPI Awareness, 논리/네이티브 화면 크기, DPR, 반올림 정책,
DPI 관련 환경 변수와 `Calibration active=true/false`를 출력한다. 보정 사용 여부는 이 로그로 확인한다.
`--trace-tracking`에는 `expected_physical_cursor` 예측값과 실제 `observed_cursor.windows_physical`도 기록한다.
예측값은 선택 모니터의 네이티브 원점에 화면 내부 논리 변위×DPR을 더해 계산하며 입력에는 사용하지 않는다.
Windows의 다중 모니터 원점 전체를 DPR로 곱하지 않는다. Qt 화면 사이의 비어 있는 영역도 입력에서 거절한다.

실행 중 논리 화면 크기·원점·DPR이 바뀌면 클릭 준비·고정 좌표·관측 이력을 초기화한다.
논리 크기가 달라지면 기존 보정을 이번 실행에서 해제하며 저장 파일은 보존한다. 원점만 바뀌면
화면 내부 좌표용 보정은 유지한다. 보정 파일의 targets가 논리 화면 범위를 벗어나거나 출력 좌표계가
물리 픽셀로 선언돼 있으면 로드하지 않는다. 예전의 유효한 논리 좌표 보정 파일은 계속 읽을 수 있다.

카메라 없이 독립적으로 확인할 수 있다.

```bash
python -m apps.dpi_diagnostics --output data/dpi_current.json
python -m apps.dpi_diagnostics --probe-cursor --output data/dpi_probe.json
python -m apps.dpi_diagnostics --effective-scales 1 1.25 1.5 2 --probe-cursor --output data/dpi_profiles.json
```

첫 명령은 조회만 한다. `--probe-cursor`는 다섯 위치로 커서를 이동한 뒤 원래 물리 위치를 복원하며
클릭을 보내지 않는다. 손추적 마우스 제어는 `m`으로 일시정지한 뒤 진단한다.
`--effective-scales`는 실제 기본 DPR을 조회하고 독립 자식 Qt 프로세스의 배율을 조절한다.
시스템 해상도와 Windows 배율 설정은 변경하지 않는다. 운영 코드에 2880×1800이나 200%를 고정하지 않는다.

2026-11-25, Windows 물리 화면 2880×1800·기본 배율 200%에서 실제 커서 좌표를 대조한 결과:

| Qt 유효 배율 | Qt 논리 화면 | 중앙 논리 좌표 → 관측한 물리 좌표 | 5개 지점 최대 오차 |
|---|---|---|---:|
| 100% | 2880×1800 | (1440,900) → (1440,900) | 0px |
| 125% | 2304×1440 | (1152,720) → (1440,900) | 0px |
| 150% | 1920×1200 | (960,600) → (1440,900) | 0px |
| 200% | 1440×900 | (720,450) → (1440,900) | 0px |

네 프로세스 모두 Per-Monitor V2였고, 각 진단의 커서 복원은 성공했으며 클릭은 0회였다.
200%는 기존 시스템 설정 그대로의 측정이다. 나머지 배율은 Qt의 프로세스별 배율 시험이며
Windows 설정을 각각 변경한 실측과는 구분한다. 음수 원점·혼합 DPI·화면 변경 중 클릭 취소는
회귀 테스트로 검증했다. 실제 다중 모니터는 이번 측정 환경에 없었다.
데스크톱 접근이 제한된 실행 환경에서는 `physical_cursor_query_failed`와 error 5가 나올 수 있다.
이때는 커서를 이동하지 않고 실패를 기록하며, 초기값 (0,0)을 관측 좌표로 간주하지 않는다.
정상 변환 경로에서 DPI 이중 적용은 재현되지 않았으므로, 웹캠의 추적·ROI·보정 문제와 분리해서 확인한다.

## 폴더 구조

```
pointer/      직접 구현 (numpy만. cv2 등 import 하면 테스트가 실패한다)
  color.py      축소(평균 풀링), BGR -> YCrCb
  segment.py    피부색 비율 히스토그램 역투영, 배경 모델(자동 노출 보정), Otsu
  morph.py      적분 영상 박스 필터, 침식/팽창/열림/닫힘, run 기반 연결 요소 라벨링
  shape.py      Moore 윤곽 추적, monotone chain 볼록 껍질, 볼록 결함, 손바닥 중심, 손가락 수, 손끝
  detector.py   위를 묶은 파이프라인 (ClassicDetector)
  filters.py    1€ 필터
  calib.py      정규화 DLT 호모그래피(9점 캘리브레이션용)
baseline/     MediaPipe 비교용 (같은 detect() 형태)
apps/         실행 앱 (입출력/화면 표시는 OpenCV, PySide6)
tests/        합성 손 영상 + OpenCV 결과와 비교하는 테스트
data/         피부색 모델, 녹화, 스냅샷 (git 제외)
```

## 작동 원리

한 줄 요약: **피부색이면서 배경과 달라진 덩어리를 손으로 보고, 그 덩어리에서 손가락 방향으로 가장 튀어나온 끝을 손끝으로 본다.**

| 단계 | 하는 일 | 알고리즘 (`pointer/`) |
|---|---|---|
| 0. 준비 | 손 없는 배경 저장(`b`), 손바닥 피부색 저장(`s`) | 배경 평균, Cr-Cb 2D 히스토그램 |
| 1. 전처리 | 1280x720 → 320x180 축소, 밝기와 색 분리 | 평균 풀링, BGR → YCrCb |
| 2. 손 분할 | 피부색이면서 배경과 달라진 픽셀만 남김 | 히스토그램 역투영(손바닥 샘플 ∪ 기본 피부 범위), 배경 차분(자동 노출 보정) |
| 3. 마스크 정리 | 잡음 제거, 구멍 메우기, 가장 큰 덩어리 = 손 | 열림·닫힘 모폴로지(적분 영상), run 기반 연결 요소 라벨링 |
| 4. 손바닥 | 덩어리를 바깥부터 깎아 마지막까지 남는 곳 = 손바닥 중심 | 반복 침식(팔각형 거리 근사) |
| 5. 손가락 수 | 손바닥 반경 2배 원이 손 영역을 가로지르는 횟수(아래쪽 굵은 구간 = 손목, 얇은 구간 = 마디 혹 제외) | 원 둘레 샘플링 |
| 6. 손끝 | 손가락 방향으로 가장 멀리 나간 윤곽점 | Moore 윤곽 추적, 투영 최대 |
| 7. 켜기 판단 | 손가락이 정확히 1개일 때만 레이저 켜기 | |
| 8. 떨림 제거, 표시 | 화면 좌표로 변환 후 투명 창에 레이저 | 1€ 필터, 스프링 평활 |

시각화용으로 볼록 껍질(monotone chain)과 볼록 결함도 계산한다.
화면 좌표 변환은 9점 캘리브레이션: 표적마다 손끝이 1초 멈춘 구간의 중앙값을 모으고(`HoldCollector`), 9쌍으로 호모그래피를 최소제곱(정규화 DLT)으로 구한다(`pointer/calib.py`).

## 측정 결과 (2026-11-14, 노트북 웹캠, 실내 조명, 1인)

MediaPipe의 "검지 하나" 판정과 검지 끝 좌표를 정답으로 놓고 `apps.replay_eval` 로 채점했다.

| 설정 | 켜짐 재현율 | 오검출 | 손끝 오차(중앙값) | 튐 |
|---|---|---|---|---|
| 초기(비율 히스토그램) | 36% | 13% | 212px | 21 |
| **현재 기본값** (녹화 1) | **93%** | **0%** | **15px** | **0** |
| **현재 기본값** (검증용 녹화 2) | **88%** | 12%* | **12px** | 4 |
| 배경 차분 끄기 | 37~51% | 38~41% | 251~387px | 19~44 |

\* 녹화 2의 오검출 대부분은 정면 주먹 장면으로, 같은 장면을 MediaPipe도 "검지 하나"로 판정한 경우가 섞여 있다.
손끝 오차는 1280x720 기준 px(12~15px ≈ 화면 폭의 1%). 처리 시간은 프레임당 약 4ms.

## 한계와 사용 규칙

- **회색 박스 안에는 손만** 들어오게 한다. 머리, 어깨, 팔꿈치가 들어오면 손과 경쟁하거나 붙어서 틀어진다.
- **배경 저장(`b`)은 필수**다. 끄면 오검출이 40% 가까이 된다. 자리나 조명이 바뀌면 `b`, `s` 를 다시 한다.
- 조명에 따라 벽(베이지 계열)이 피부색 범위에 걸릴 수 있다. 지금은 배경 차분이 막아준다.
- 손가락이 카메라를 정면으로 향하면 짧아 보여 인식이 떨어진다(검지는 위로 세운다).

## 남은 일

- 실제 손으로 캘리브레이션 정확도 측정(표적 25개 위치 오차, 기획서 2-4)
- 조명 3종 × 배경 2종 조건별 측정(`apps.check_session` 으로 찍고 `apps.replay_eval` 로 비교)
- PPT 슬라이드쇼 위, Zoom 화면 공유에서 오버레이가 보이는지 확인
- 과제 규칙에서 `cv2.cvtColor`, `cv2.resize` 범위 확인(핵심 로직에서는 이미 쓰지 않음)
