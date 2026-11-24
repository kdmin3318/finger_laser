"""기존 NumPy 검출기를 유지하고 MediaPipe 검지 관측을 결합한다."""
import math
from dataclasses import dataclass

from pointer.detector import ClassicDetector, Detection


@dataclass
class HybridDetection(Detection):
    source: str = "none"
    landmarks: tuple | None = None


class HybridDetector(ClassicDetector):
    """detect/sample_skin/add_background 인터페이스는 ClassicDetector와 같다.

    랜드마크가 없으면 기존 검출 결과로 돌아간다. 기존 탐색 영역 밖의 손은 결합하지 않는다.
    landmark_detector 주입은 모델 파일이나 카메라 없이 결합 로직을 검증할 때 쓴다.
    """

    def __init__(self, *args, landmark_detector=None, **kwargs):
        super().__init__(*args, **kwargs)
        if landmark_detector is None:
            from baseline.mediapipe_detector import MediaPipeDetector
            landmark_detector = MediaPipeDetector()
        self.landmark_detector = landmark_detector

    def detect(self, frame):
        classic = super().detect(frame)
        landmark = self.landmark_detector.detect(frame)
        out = HybridDetection(**vars(classic), source="classic" if classic.tip else "none")
        points = self.landmark_detector.landmarks
        if points is None or len(points) != 21 or landmark.tip is None:
            return out
        snapshot = tuple((float(p.x), float(p.y), float(p.z)) for p in points)
        if not all(math.isfinite(v) for p in snapshot for v in p):
            return out
        x, y = snapshot[8][:2]
        x0, y0, x1, y1 = self.region
        if not (x0 <= x < x1 and y0 <= y < y1):
            return out
        out.landmarks = snapshot
        out.tip = (x, y)
        out.fingers = landmark.fingers
        out.source = "mediapipe"
        if classic.tip is not None and math.dist(classic.tip, out.tip) <= 0.06:
            out.tip = tuple(0.75 * m + 0.25 * c for m, c in zip(out.tip, classic.tip))
            out.source = "fused"
        out.timings = {**classic.timings, **landmark.timings}
        return out

    def close(self):
        self.landmark_detector.close()
