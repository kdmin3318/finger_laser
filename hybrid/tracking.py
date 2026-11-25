"""회전과 종횡비를 고려한 손가락 자세 및 검지 위치 검증. 외부 모델 의존성 없음."""
import math
from dataclasses import dataclass

TRACKING_GRACE = 0.25  # 처리 지연과 짧은 검출 공백에 같은 기준을 사용한다.


@dataclass(frozen=True)
class TrackingSample:
    timestamp: float
    tip: tuple | None
    states: tuple | None
    source: str = "unknown"
    status: str = "tracked"
    metrics: tuple | None = None
    finger_vectors: tuple | None = None
    raw_classic: tuple | None = None
    raw_mediapipe: tuple | None = None
    fused_tip: tuple | None = None
    frame_size: tuple | None = None
    rejection: str | None = None
    timings: tuple = ()

    @property
    def pointer_tip(self):
        """검증된 손에서는 실제 검지 랜드마크를 커서 기준으로 삼는다."""
        raw = self.raw_mediapipe
        if (self.status == "tracked" and self.source in ("mediapipe", "fused")
                and raw is not None and len(raw) == 2
                and all(math.isfinite(v) and 0 <= v <= 1 for v in raw)):
            return raw
        return self.tip


def finger_metrics(points, aspect=1.0):
    """검지부터 소지까지 (PIP 각도, 손목 기준 길이 비율)을 반환한다.

    PIP 관절 각도와 손목 기준 길이를 함께 사용한다. x/y/z의 단위를 맞춰
    손 회전이나 가로 영상의 종횡비가 굽힘 판정을 왜곡하지 않게 한다.
    """
    xyz = [(x * aspect, y, z * aspect) for x, y, z in points]
    wrist = xyz[0]
    metrics = []
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        a = tuple(x - y for x, y in zip(xyz[mcp], xyz[pip]))
        b = tuple(x - y for x, y in zip(xyz[tip], xyz[pip]))
        denom = math.dist(xyz[mcp], xyz[pip]) * math.dist(xyz[tip], xyz[pip])
        pip_dist = math.dist(wrist, xyz[pip])
        if denom < 1e-10 or pip_dist < 1e-10:
            metrics.append(None)
            continue
        cosine = sum(x * y for x, y in zip(a, b)) / denom
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        ratio = math.dist(wrist, xyz[tip]) / pip_dist
        metrics.append((angle, ratio))
    return tuple(metrics)


def finger_states(points, aspect=1.0):
    """연속 계측값을 extended/bent/transition 자세로 분류한다."""
    states = []
    for measurement in finger_metrics(points, aspect):
        if measurement is None:
            states.append("transition")
            continue
        angle, ratio = measurement
        if angle >= 145 and ratio >= 1.06:
            states.append("extended")
        elif angle <= 115 or ratio <= 1.02:
            states.append("bent")
        else:
            states.append("transition")
    return tuple(states)


class FingerPoseTracker:
    """검지와 중지에 같은 진입/유지 기준을 적용해 경계값 흔들림을 줄인다."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = ("transition",) * 4

    def update(self, measurements):
        states = []
        for previous, measurement in zip(self.previous, measurements):
            if measurement is None or not all(math.isfinite(v) for v in measurement):
                states.append("transition")
                continue
            angle, ratio = measurement
            if angle >= 145 and ratio >= 1.06:
                state = "extended"
            elif angle <= 115 or ratio <= 1.02:
                state = "bent"
            elif previous == "extended" and angle >= 135 and ratio >= 1.04:
                state = "extended"
            elif previous == "bent" and (angle <= 125 or ratio <= 1.04):
                state = "bent"
            else:
                state = "transition"
            states.append(state)
        self.previous = tuple(states)
        return self.previous


class IndexTracker:
    """큰 단발성 좌표 튐은 버리고 연속된 새 위치는 빠르게 받아들인다."""

    def __init__(self, max_jump=0.18, confirmation_radius=0.06, reset_after=0.25):
        self.max_jump = max_jump
        self.confirmation_radius = confirmation_radius
        self.reset_after = reset_after
        self.reset()

    def reset(self):
        self.tip = self.pending = self.timestamp = None

    def update(self, tip, timestamp, allow_jump=False):
        if tip is None:
            self.reset()
            return None
        if self.timestamp is not None and (timestamp <= self.timestamp
                                         or timestamp - self.timestamp > self.reset_after):
            self.reset()
        self.timestamp = timestamp
        if not allow_jump and self.tip is not None and math.dist(tip, self.tip) > self.max_jump:
            if self.pending is None or math.dist(tip, self.pending) > self.confirmation_radius:
                self.pending = tip
                return None
        self.tip, self.pending = tip, None
        return tip
