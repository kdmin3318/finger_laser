"""비교용 베이스라인: MediaPipe Hand Landmarker (사전학습 모델). 핵심 구현에는 쓰지 않는다.

ClassicDetector 와 같은 형태(detect(frame) -> Detection)로 감싸서 같은 앱/평가에 끼워 넣는다.
"""
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from pointer.detector import Detection

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
WRIST = 0
INDEX_FINGER_TIP = 8
# (끝, 둘째 마디) 쌍: 검지, 중지, 약지, 소지
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]


def create_landmarker():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH}\n받는 곳: {MODEL_URL}")
    options = vision.HandLandmarkerOptions(
        # Windows의 한글 경로도 Python에서 읽은 바이트로 전달하면 로딩할 수 있다.
        base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,  # 프레임 간 추적 사용, 동기 호출
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


class MediaPipeDetector:
    def __init__(self):
        self.landmarker = create_landmarker()
        self.t0 = time.perf_counter()
        self.last_ts = -1
        self.landmarks = None

    def detect(self, frame):
        t0 = time.perf_counter()
        ts = max(int((t0 - self.t0) * 1000), self.last_ts + 1)  # VIDEO 모드는 시각이 단조 증가해야 함
        self.last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        det = Detection(timings={"mediapipe": time.perf_counter() - t0})
        self.landmarks = result.hand_landmarks[0] if result.hand_landmarks else None
        if self.landmarks is None:
            return det
        lm = self.landmarks
        det.tip = (lm[INDEX_FINGER_TIP].x, lm[INDEX_FINGER_TIP].y)
        # 손가락 끝이 둘째 마디보다 손목에서 멀면 편 것으로 본다(엄지 제외)
        dist = lambda i: ((lm[i].x - lm[WRIST].x) ** 2 + (lm[i].y - lm[WRIST].y) ** 2) ** 0.5
        det.fingers = sum(dist(tip) > dist(pip) * 1.1 for tip, pip in FINGERS)
        # 공정한 비교를 위해 '검지만' 조건을 맞춘다: 검지가 접혀 있으면 활성 아님
        if dist(8) <= dist(6) * 1.1:
            det.fingers = 0
        return det

    def close(self):
        self.landmarker.close()
