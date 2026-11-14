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

| 앱 | 키 |
|---|---|
| `apps.debug_view` | `b` 배경, `c` 배경 지우기, `s` 피부색, `[` `]` 피부 임계값, `m` MediaPipe 비교(파란 원), `r` 녹화(`data/`), `w` 화면 저장, `q` 종료 |
| `apps.overlay` | `b` 배경, `s` 피부색, `Space` 레이저 켜기/끄기, `g` 검지 조건 켜기/끄기, `p` 미리보기, `q` 종료 |

`apps.overlay` 옵션:
- `--screen 1`: 두 번째 모니터(프로젝터 확장 화면)에 띄우기
- `--roi X0 Y0 X1 Y1`: 화면 전체에 대응시킬 카메라 영역(0~1 비율, 기본 `0.66 0.12 0.94 0.47`). 미리보기의 노란 사각형
- `--region X0 Y0 X1 Y1`: 손을 찾는 카메라 영역(회색 사각형). 얼굴이 빠지게 잡을수록 오검출이 준다
- `--no-gate`: 검지 하나 조건 없이 손끝이 보이면 항상 표시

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

시각화용으로 볼록 껍질(monotone chain)과 볼록 결함도 계산한다. 9점 캘리브레이션용 호모그래피(정규화 DLT)는 `pointer/calib.py` 에 있고 화면 UI는 아직 없다.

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

- 9점 캘리브레이션 화면(`apps/overlay.py` 의 `map_to_screen()` 교체)
- 조명 3종 × 배경 2종 조건별 측정(`apps.check_session` 으로 찍고 `apps.replay_eval` 로 비교)
- PPT 슬라이드쇼 위, Zoom 화면 공유에서 오버레이가 보이는지 확인
- 과제 규칙에서 `cv2.cvtColor`, `cv2.resize` 범위 확인(핵심 로직에서는 이미 쓰지 않음)
