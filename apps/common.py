"""앱 공용: 카메라 열기, 검출 결과 그리기 (입출력/시각화 전용이라 OpenCV 사용)."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if getattr(sys, "frozen", False) and sys.platform == "win32":
    # 빌드한 exe 폴더는 다시 빌드하거나 옮기면 사라지므로 사용자 폴더(%APPDATA%\FingerLaser)에 저장한다
    DATA = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "FingerLaser"
elif getattr(sys, "frozen", False):
    # 패키징한 .app 안은 다시 빌드하면 지워지므로 사용자 폴더에 저장한다
    DATA = Path.home() / "Library" / "Application Support" / "FingerLaser"
else:
    DATA = ROOT / "data"
SKIN_PATH = DATA / "skin_hist.npy"
# 노트북 웹캠은 얼굴이 가운데를 차지하므로, 오른손을 얼굴 오른쪽 옆(거울 화면의 오른쪽 띠)에서 쓴다.
# 2026-11-14 점검 세션에서 이 배치로 재현율 93%, 오검출 0% (apps.replay_eval).
DEFAULT_REGION = (0.62, 0.05, 1.0, 1.0)   # 손을 찾는 영역(정규화). 얼굴이 들어오면 오검출이 는다
SAMPLE_BOX = (0.72, 0.4, 0.9, 0.62)       # 손바닥을 대는 상자(정규화). 손을 찾는 영역 안에 둔다
POINT_ROI = (0.66, 0.12, 0.94, 0.47)      # 화면 전체에 대응시키는 영역. 세션에서 검지 끝이 움직인 범위 기준


def open_camera(index=0, width=1280, height=720):
    if sys.platform == "darwin":
        backends = (("AVFoundation", cv2.CAP_AVFOUNDATION),)
    else:
        # Windows 노트북에서는 MSMF가 DirectShow보다 빨랐다. 실패하면 DirectShow로.
        backends = (("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW))
    for name, backend in backends:
        print(f"웹캠 여는 중... ({name})", flush=True)
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            break
        cap.release()
    else:
        message = f"웹캠 {index}번을 열 수 없습니다. 다른 앱이 카메라를 쓰고 있는지 확인하세요."
        if sys.platform == "darwin":
            message += " 시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 실행한 앱의 접근을 허용한 뒤 다시 실행하세요."
        raise RuntimeError(message)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    print(f"웹캠 열림: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}", flush=True)
    return cap


def norm_rect_px(rect, w, h):
    x0, y0, x1, y1 = rect
    return (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))


def proc_to_frame(det_cfg, frame_shape):
    """처리 해상도 좌표 -> 원본 프레임 픽셀 좌표 변환 함수."""
    h, w = frame_shape[:2]
    px0, py0 = int(det_cfg.region[0] * w), int(det_cfg.region[1] * h)
    s = det_cfg.scale
    return lambda x, y: (int(px0 + (x + 0.5) * s), int(py0 + (y + 0.5) * s))


def draw_detection(img, det, to_frame, scale_to_img=1.0):
    """윤곽(초록), 볼록 껍질(노랑), 결함(파랑), 손바닥(보라), 손가락 세는 원(분홍), 손끝(빨강)."""
    f = lambda x, y: tuple(int(v * scale_to_img) for v in to_frame(x, y))
    if det.contour is not None and len(det.contour) > 2:
        pts = np.array([f(x, y) for x, y in det.contour], np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
        if det.hull is not None and len(det.hull) > 2:
            cv2.polylines(img, [pts[det.hull]], True, (0, 220, 255), 1, cv2.LINE_AA)
        for _, _, far, _ in det.defects[:6]:
            cv2.circle(img, tuple(pts[far]), 4, (255, 120, 0), -1)
    if det.palm is not None:
        cx, cy, r = det.palm
        c = f(cx, cy)
        k = to_frame(1, 0)[0] - to_frame(0, 0)[0]  # 처리 1px 이 원본 몇 px 인지
        cv2.circle(img, c, max(2, int(r * k * scale_to_img)), (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(img, c, max(2, int(det.circle_r * k * scale_to_img)), (180, 105, 255), 1, cv2.LINE_AA)
        cv2.circle(img, c, 3, (255, 0, 255), -1)
    if det.tip_px is not None:
        color = (0, 0, 255) if det.active else (120, 120, 255)
        cv2.circle(img, f(*det.tip_px), 7, color, -1, cv2.LINE_AA)
    if det.pair is not None:
        index, thumb = (f(*p) for p in det.pair)
        cv2.line(img, index, thumb, (255, 255, 0), 2)
        for pt in (index, thumb):
            cv2.circle(img, pt, 5, (255, 255, 0), 2)
