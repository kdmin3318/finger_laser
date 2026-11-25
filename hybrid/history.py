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
        # 완만한 굽힘은 한 프레임 임계값을 넘지 않을 수 있다. 최근 연속 하강 구간을 거슬러
        # 올라가 그 직전 좌표를 선택한다. 좌표/각도 이력의 시간 범위는 동일하게 220ms다.
        recent = [r for r in self._recent(sample.timestamp, mode)
                  if r.sample.metrics is not None and r.sample.metrics[finger] is not None]
        chain = recent + [PoseRecord(sample, None, mode)]
        start = len(chain) - 1
        while start > 0:
            previous = chain[start - 1].sample.metrics[finger]
            following = chain[start].sample.metrics[finger]
            angle_step, ratio_step = previous[0] - following[0], previous[1] - following[1]
            # 카메라를 향해 접으면 PIP 각도보다 손끝 길이 비율이 먼저 줄어들 수 있다.
            # 각도 또는 길이가 연속 감소하고 다른 계측값이 펴짐을 나타내지 않아야 한다.
            if not (angle_step >= 0.2 and ratio_step >= -0.01
                    or ratio_step >= 0.002 and angle_step >= -0.5):
                break
            start -= 1
        if len(chain) - 1 - start >= 3:
            before = chain[start]
            before_vector, current_vector = before.sample.finger_vectors, sample.finger_vectors
            relative = (math.dist(before_vector[finger], current_vector[finger])
                        if before_vector is not None and current_vector is not None
                        else math.dist(before.sample.tip, sample.tip))
            drop = before.sample.metrics[finger][0] - current[0]
            ratio_drop = before.sample.metrics[finger][1] - current[1]
            if (drop >= 1 or ratio_drop >= 0.01) and relative >= 0.001 and before.screen is not None:
                return BendOnset(before.sample.timestamp, before.screen, mode,
                                 before.sample.metrics[finger][0], current[0], "sustained_closing_trend")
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
