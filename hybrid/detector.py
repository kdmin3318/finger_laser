"""기존 NumPy 검출기를 유지하고 MediaPipe 검지 관측을 결합한다."""
import math
import time
from dataclasses import dataclass

import numpy as np

from hybrid.tracking import TRACKING_GRACE, FingerPoseTracker, IndexTracker, finger_metrics
from hybrid.coordinates import normalized_point
from pointer.detector import ClassicDetector, Detection


@dataclass
class HybridDetection(Detection):
    source: str = "none"
    landmarks: tuple | None = None
    finger_states: tuple | None = None
    finger_metrics: tuple | None = None
    tracking_state: str = "tracked"
    finger_vectors: tuple | None = None
    raw_classic: tuple | None = None
    raw_mediapipe: tuple | None = None
    fused_tip: tuple | None = None
    rejection: str | None = None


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
        self.pose_tracker = FingerPoseTracker()
        self.last_landmark_time = None
        self.last_observed_time = None
        self.last_tip = self.classic_anchor = None
        self.fusion_offset = None
        self.coast_time = TRACKING_GRACE
        self.last_landmarks = None

    def detect(self, frame):
        start = time.perf_counter()
        classic = super().detect(frame)
        classic_end = time.perf_counter()
        landmark = self.landmark_detector.detect(frame)
        landmark_end = time.perf_counter()
        out = self._combine(frame, classic, landmark, self.clock())
        out.raw_classic, out.raw_mediapipe = classic.tip, landmark.tip
        if out.fused_tip is None:
            out.fused_tip = out.tip
        end = time.perf_counter()
        out.timings = {**classic.timings, **landmark.timings,
                       "classic_total": classic_end - start,
                       "mediapipe_total": landmark_end - classic_end,
                       "fusion": end - landmark_end, "total": end - start}
        return out

    def _missing(self, out, classic, now):
        self.pose_tracker.reset()
        out.tracking_state = "lost"
        if self.last_observed_time is not None and now - self.last_observed_time <= self.coast_time:
            out.tracking_state = "coasting"
            out.tip = self.last_tip
            # 마지막에 같은 손으로 확인된 고전 검출 좌표의 변위만 짧게 사용한다.
            if (classic.active and normalized_point(classic.tip) and self.classic_anchor is not None
                    and math.dist(classic.tip, self.classic_anchor) <= 0.06):
                proposed = tuple(p + c - a for p, c, a in
                                 zip(self.last_tip, classic.tip, self.classic_anchor))
                if normalized_point(proposed):
                    out.tip = proposed
                    out.source = "classic"
                    out.tracking_state = "fallback"
                    self.last_tip, self.classic_anchor = out.tip, classic.tip
                    self.last_observed_time = now
                else:
                    out.source = "held"
                    out.rejection = "invalid_classic_fallback"
            else:
                out.source = "held"
            out.fingers = 1
        else:
            self.index_tracker.reset()
            self.fusion_offset = None
            self.classic_anchor = None
            self.last_landmarks = None
        return out

    def _combine(self, frame, classic, landmark, now):
        out = HybridDetection(**vars(classic), source="classic" if classic.tip else "none")
        points = self.landmark_detector.landmarks
        if points is None or len(points) != 21 or landmark.tip is None:
            out.rejection = "missing_landmarks"
            return self._missing(out, classic, now)
        snapshot = tuple((float(p.x), float(p.y), float(p.z)) for p in points)
        if not all(math.isfinite(v) for p in snapshot for v in p):
            out.rejection = "nonfinite_landmarks"
            return self._missing(out, classic, now)
        x, y = snapshot[8][:2]
        x0, y0, x1, y1 = self.region
        # region은 NumPy 탐색 crop이다. 전체 프레임에서 검출한 MediaPipe 좌표를 이 crop으로
        # 잘라 버리면 유효한 검지를 버리고 잘못된 Classic fallback으로 전환할 수 있다.
        if not normalized_point((x, y)):
            out.rejection = "invalid_mediapipe_coordinate"
            return self._missing(out, classic, now)
        out.landmarks = snapshot
        out.tip = (x, y)
        h, w = frame.shape[:2]
        out.finger_metrics = finger_metrics(snapshot, aspect=w / h)
        # 화면 밖으로 나간 중지는 클릭용으로 유효한 굽힘 관측이 아니다.
        if not normalized_point(snapshot[12][:2]):
            out.finger_metrics = (out.finger_metrics[0], None, *out.finger_metrics[2:])
        out.finger_states = self.pose_tracker.update(out.finger_metrics)
        out.finger_vectors = tuple(tuple((snapshot[tip][axis] - snapshot[base][axis])
                                        * (w / h if axis != 1 else 1)
                                        for axis in range(3)) for tip, base in ((8, 5), (12, 9)))
        out.fingers = (out.finger_states.count("extended")
                       if out.finger_states[0] == "extended" else 0)
        out.source = "mediapipe"
        candidate = classic.tip if normalized_point(classic.tip) else None
        if classic.contour is not None and len(classic.contour):
            # 고전 검출기가 다른 손가락 끝을 골라도 검지 가까운 윤곽만 결합한다.
            px0, py0 = int(x0 * w), int(y0 * h)
            candidates = (classic.contour.astype(float) + 0.5) * self.scale
            candidates = (candidates + (px0, py0)) / (w, h)
            candidates = candidates[np.isfinite(candidates).all(axis=1)
                                    & (candidates >= 0).all(axis=1) & (candidates <= 1).all(axis=1)]
            candidate = (candidates[np.argmin(np.sum((candidates - out.tip) ** 2, axis=1))]
                         if len(candidates) else None)
        offset = (0.0, 0.0)
        if classic.active and candidate is not None and math.dist(candidate, out.tip) <= 0.06:
            offset = tuple(0.25 * (c - m) for m, c in zip(out.tip, candidate))
            out.source = "fused"
        # 전체 좌표가 아닌 두 검출기의 작은 차이만 완만하게 바꾼다.
        if self.fusion_offset is None:
            self.fusion_offset = offset
        else:
            dt = max(0.001, now - self.last_landmark_time) if self.last_landmark_time is not None else 0.03
            alpha = min(1.0, dt / (0.08 + dt))
            self.fusion_offset = tuple(a + alpha * (b - a) for a, b in zip(self.fusion_offset, offset))
        proposed = tuple(a + b for a, b in zip(out.tip, self.fusion_offset))
        if not normalized_point(proposed):
            # 이전 프레임의 보정량이 카메라 경계를 넘기면 유효한 MediaPipe 관측을 사용한다.
            proposed = out.tip
            self.fusion_offset = (0.0, 0.0)
            out.source, out.rejection = "mediapipe", "invalid_fusion_correction"
        coherent = False
        if self.last_landmarks is not None:
            tip_delta = np.subtract(snapshot[8][:2], self.last_landmarks[8][:2])
            # 손 전체 또는 검지 PIP도 함께 움직인 경우는 고립된 손끝 이상치가 아니다.
            coherent = any(np.linalg.norm(tip_delta - np.subtract(snapshot[i][:2], self.last_landmarks[i][:2]))
                           <= 0.06 for i in (0, 6, 9))
            if not coherent and np.linalg.norm(tip_delta) > self.index_tracker.max_jump:
                previous = finger_metrics(self.last_landmarks, aspect=w / h)[0]
                current = out.finger_metrics[0]
                # 손가락을 접으며 MCP 쪽으로 이동하는 큰 변위는 클릭에 필요한 관측이다.
                coherent = (previous is not None and current is not None
                            and previous[0] - current[0] >= 8
                            and math.dist(snapshot[8], snapshot[5])
                            <= math.dist(self.last_landmarks[8], self.last_landmarks[5]))
        out.fused_tip = proposed
        out.tip = self.index_tracker.update(proposed, now, allow_jump=coherent)
        if out.tip is None:
            # 이동 좌표 거절과 손 검출 실패는 다르다. 현재 프레임에서 검증한
            # 관절/굽힘은 보존하되, 위치는 마지막 정상 검지에서 움직이지 않는다.
            # 마우스는 확정된 고정 상태에서만 이 관측을 클릭 판정에 사용한다.
            out.tip = self.last_tip
            out.source, out.tracking_state = "held", "pose_only"
            out.rejection = "isolated_tip_jump"
            return out
        self.last_tip, self.last_landmark_time = out.tip, now
        self.last_observed_time = now
        self.last_landmarks = snapshot
        self.classic_anchor = (classic.tip if normalized_point(classic.tip)
                               and math.dist(classic.tip, out.tip) <= 0.06 else None)
        return out

    def close(self):
        self.landmark_detector.close()
