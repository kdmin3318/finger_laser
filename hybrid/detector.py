"""기존 NumPy 검출기를 유지하고 MediaPipe 검지 관측을 결합한다."""
import math
import time
from dataclasses import dataclass

import numpy as np

from hybrid.tracking import IndexTracker, finger_metrics, finger_states
from pointer.detector import ClassicDetector, Detection


@dataclass
class HybridDetection(Detection):
    source: str = "none"
    landmarks: tuple | None = None
    finger_states: tuple | None = None
    finger_metrics: tuple | None = None
    tracking_state: str = "tracked"


class HybridDetector(ClassicDetector):
    """detect/sample_skin/add_background 인터페이스는 ClassicDetector와 같다.

    랜드마크가 없으면 기존 검출 결과로 돌아간다. 기존 탐색 영역 밖의 손은 결합하지 않는다.
    landmark_detector 주입은 모델 파일이나 카메라 없이 결합 로직을 검증할 때 쓴다.
    """

    def __init__(self, *args, landmark_detector=None, clock=None, **kwargs):
        super().__init__(*args, **kwargs)
        if landmark_detector is None:
            from baseline.mediapipe_detector import MediaPipeDetector
            landmark_detector = MediaPipeDetector()
        self.landmark_detector = landmark_detector
        self.clock = clock or time.perf_counter
        self.index_tracker = IndexTracker()
        self.last_landmark_time = None
        self.last_observed_time = None
        self.last_tip = self.classic_anchor = None
        self.fusion_offset = None
        self.coast_time = 0.18

    def detect(self, frame):
        start = time.perf_counter()
        classic = super().detect(frame)
        classic_end = time.perf_counter()
        landmark = self.landmark_detector.detect(frame)
        landmark_end = time.perf_counter()
        out = self._combine(frame, classic, landmark, self.clock())
        end = time.perf_counter()
        out.timings = {**classic.timings, **landmark.timings,
                       "classic_total": classic_end - start,
                       "mediapipe_total": landmark_end - classic_end,
                       "fusion": end - landmark_end, "total": end - start}
        return out

    def _missing(self, out, classic, now):
        out.tracking_state = "lost"
        if self.last_observed_time is not None and now - self.last_observed_time <= self.coast_time:
            out.tracking_state = "coasting"
            out.tip = self.last_tip
            # 마지막에 같은 손으로 확인된 고전 검출 좌표의 변위만 짧게 사용한다.
            if (classic.active and self.classic_anchor is not None
                    and math.dist(classic.tip, self.classic_anchor) <= 0.06):
                out.tip = tuple(p + c - a for p, c, a in
                                zip(self.last_tip, classic.tip, self.classic_anchor))
                out.source = "classic"
                out.tracking_state = "fallback"
                self.last_tip, self.classic_anchor = out.tip, classic.tip
                self.last_observed_time = now
            else:
                out.source = "held"
            out.fingers = 1
        else:
            self.index_tracker.reset()
            self.fusion_offset = None
            self.classic_anchor = None
        return out

    def _combine(self, frame, classic, landmark, now):
        out = HybridDetection(**vars(classic), source="classic" if classic.tip else "none")
        points = self.landmark_detector.landmarks
        if points is None or len(points) != 21 or landmark.tip is None:
            return self._missing(out, classic, now)
        snapshot = tuple((float(p.x), float(p.y), float(p.z)) for p in points)
        if not all(math.isfinite(v) for p in snapshot for v in p):
            return self._missing(out, classic, now)
        x, y = snapshot[8][:2]
        x0, y0, x1, y1 = self.region
        if not (x0 <= x < x1 and y0 <= y < y1):
            return self._missing(out, classic, now)
        out.landmarks = snapshot
        out.tip = (x, y)
        h, w = frame.shape[:2]
        out.finger_states = finger_states(snapshot, aspect=w / h)
        out.finger_metrics = finger_metrics(snapshot, aspect=w / h)
        out.fingers = (out.finger_states.count("extended")
                       if out.finger_states[0] == "extended" else 0)
        out.source = "mediapipe"
        candidate = classic.tip
        if classic.contour is not None and len(classic.contour):
            # 고전 검출기가 다른 손가락 끝을 골라도 검지 가까운 윤곽만 결합한다.
            px0, py0 = int(x0 * w), int(y0 * h)
            candidates = (classic.contour.astype(float) + 0.5) * self.scale
            candidates = (candidates + (px0, py0)) / (w, h)
            candidate = candidates[np.argmin(np.sum((candidates - out.tip) ** 2, axis=1))]
        offset = (0.0, 0.0)
        if candidate is not None and math.dist(candidate, out.tip) <= 0.06:
            offset = tuple(0.25 * (c - m) for m, c in zip(out.tip, candidate))
            out.source = "fused"
        # 전체 좌표가 아닌 두 검출기의 작은 차이만 완만하게 바꾼다.
        if self.fusion_offset is None:
            self.fusion_offset = offset
        else:
            dt = max(0.001, now - self.last_landmark_time) if self.last_landmark_time is not None else 0.03
            alpha = min(1.0, dt / (0.08 + dt))
            self.fusion_offset = tuple(a + alpha * (b - a) for a, b in zip(self.fusion_offset, offset))
        out.tip = self.index_tracker.update(tuple(a + b for a, b in zip(out.tip, self.fusion_offset)), now)
        if out.tip is None:
            # 단발성 좌표 이상은 추적 손실로 취급하지 않는다. 클릭에는 사용하지 않는다.
            return self._missing(HybridDetection(**vars(classic), source="held"), classic, now)
        self.last_tip, self.last_landmark_time = out.tip, now
        self.last_observed_time = now
        self.classic_anchor = (classic.tip if classic.tip is not None
                               and math.dist(classic.tip, out.tip) <= 0.06 else None)
        return out

    def close(self):
        self.landmark_detector.close()
