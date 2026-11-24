"""최근 220ms 관측에서 초기 굽힘과 굽힘 직전 표시 좌표를 찾는다."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass
class PoseRecord:
    sample: object
    screen: tuple | None
    mode: str | None


@dataclass(frozen=True)
class BendOnset:
    timestamp: float
    position: tuple
    mode: str
    reference_angle: float | None
    current_angle: float | None
    reason: str


class BendHistory:
    def __init__(self, window=0.22):
        self.window = window
        self.records = deque(maxlen=120)

    def clear(self):
        self.records.clear()

    def _recent(self, timestamp, mode):
        while self.records and timestamp - self.records[0].sample.timestamp > self.window:
            self.records.popleft()
        return [r for r in self.records if r.mode == mode and r.screen is not None]

    def baseline(self, timestamp, mode):
        recent = self._recent(timestamp, mode)
        finger = 0 if mode == "left" else 1
        measured = [r for r in recent if r.sample.metrics is not None and r.sample.metrics[finger] is not None]
        if not measured:
            return recent[-1] if recent else None
        stable = [r for previous, r in zip(measured, measured[1:])
                  if abs(previous.sample.metrics[finger][0] - r.sample.metrics[finger][0]) <= 3]
        if stable:
            measured = stable
        peak = max(r.sample.metrics[finger][0] for r in measured)
        # 가장 최근의 펴진 안정 구간을 고른다. 준비 시작 시의 오래된 단일 각도는 쓰지 않는다.
        return next(r for r in reversed(measured) if r.sample.metrics[finger][0] >= peak - 2)

    def onset(self, sample, mode):
        baseline = self.baseline(sample.timestamp, mode)
        finger = 0 if mode == "left" else 1
        if baseline is None or sample.metrics is None or baseline.sample.metrics is None:
            return None
        current, reference = sample.metrics[finger], baseline.sample.metrics[finger]
        if current is None or reference is None:
            return None
        angle_drop, ratio_drop = reference[0] - current[0], reference[1] - current[1]
        old_vectors, new_vectors = baseline.sample.finger_vectors, sample.finger_vectors
        if old_vectors is not None and new_vectors is not None:
            movement = math.dist(old_vectors[finger], new_vectors[finger])
        else:
            movement = math.dist(baseline.sample.tip, sample.tip)
        # 작은 각도 변화는 손끝의 상대 이동이 동반될 때만 굽힘 시작으로 인정한다.
        if angle_drop >= 8 or (movement >= 0.003 and (angle_drop >= 3 or ratio_drop >= 0.04)):
            return BendOnset(baseline.sample.timestamp, baseline.screen, mode, reference[0], current[0],
                             "angle_and_relative_tip_motion" if movement >= 0.003 else "angle_drop")
        return None

    def append(self, sample, screen, mode):
        self._recent(sample.timestamp, mode)
        self.records.append(PoseRecord(sample, tuple(screen) if screen is not None else None, mode))

    def update_displayed(self, timestamp, position):
        if self.records and self.records[-1].sample.timestamp == timestamp:
            self.records[-1].screen = tuple(position)
