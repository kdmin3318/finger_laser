# finger_laser

노트북 웹캠으로 검지 끝을 찾아, 발표 슬라이드 위에 레이저 포인터 같은 빨간 점을 띄우는 영상처리 팀 프로젝트.

- 지금 있는 코드는 **비교용 베이스라인**(MediaPipe 손 추적)과 **오버레이 표시부**다.
- 핵심인 손끝 검출은 고전 영상처리(피부색 히스토그램, 모폴로지, 윤곽/볼록 껍질)로 **numpy 직접 구현** 예정이다. OpenCV는 입출력(카메라, 화면 표시)에만 쓴다.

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

Git Bash에서는 Ctrl+C가 먹히도록 `winpty`를 붙인다. PowerShell에서는 `python ...`만 쓰면 된다.

```bash
winpty python step1_fingertip.py   # 웹캠 창에서 검지 끝에 빨간 점
winpty python step4_overlay.py     # 화면 전체 투명 오버레이 레이저 포인터
```

| 파일 | 내용 | 조작 |
|---|---|---|
| `step1_fingertip.py` | MediaPipe 베이스라인, 웹캠 창에 검지 끝 표시 | 창 선택 후 `q`/`ESC` 종료, `l` 관절선, `m` 좌우 반전 |
| `step4_overlay.py` | 클릭이 통과되는 투명 창에 레이저 점 표시, 카메라 미리보기 창 | 컨트롤 창 선택 후 `q`/`ESC` 종료, `Space` 레이저 켜기/끄기, `p` 미리보기 |

`step4_overlay.py` 옵션:
- `--screen 1`: 두 번째 모니터(프로젝터 확장 화면)에 띄우기
- `--roi X0 Y0 X1 Y1`: 화면 전체에 대응시킬 카메라 영역(0~1 비율, 기본 `0.25 0.2 0.75 0.7`). 미리보기의 노란 사각형이다.

## 구현 계획 (직접 구현할 부분)

| 단계 | 내용 | 알고리즘 |
|---|---|---|
| 1. 전처리 | 축소, 색공간 변환 | 평균 풀링, RGB → YCrCb 행렬 곱 |
| 2. 손 분할 | 피부 확률 + 배경 차이 → 이진 마스크 | Cr-Cb 2D 히스토그램 역투영, 배경 차분, 임계값/Otsu |
| 3. 마스크 정리 | 잡음과 구멍 제거, 손 덩어리 선택 | 열림·닫힘 모폴로지, 연결 요소 라벨링 |
| 4. 형태 분석 | 손끝 위치, 펴진 손가락 수 | Moore 윤곽 추적, monotone chain 볼록 껍질, 볼록 결함 |
| 5. 좌표 변환 | 카메라 좌표 → 슬라이드 좌표 | 9점 캘리브레이션, 최소제곱 호모그래피(DLT) |
| 6. 떨림 제거 | 점 안정화 | 1€ 필터 |

정해둔 것:
- 자세는 **검지를 세우고 손바닥이 카메라를 향하게** 고정한다. 손끝은 손 덩어리의 가장 위쪽 점, 펴진 손가락이 1개일 때만 점을 켠다.
- 연결 지점: `step4_overlay.py` 의 `Tracker`(손끝 찾기)를 직접 구현으로 바꾸고, `map_to_screen()` 을 캘리브레이션 결과로 바꾼다. MediaPipe는 비교용으로 남긴다.
- 평가: 표적 25개 위치 오차·성공률, 3초 유지 떨림(표준편차), fps·지연. 조명 3종 × 배경 2종 조건별로 우리 방식과 MediaPipe를 비교한다.

확인 필요:
- 과제 규칙에서 `cv2.cvtColor`, `cv2.resize` 가 "입출력"에 포함되는지 (애매하면 직접 구현)
- PPT 슬라이드쇼 위, Zoom 화면 공유에서 오버레이가 보이는지
