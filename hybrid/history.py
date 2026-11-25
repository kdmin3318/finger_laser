"""이동 모드의 최근 표시 좌표만 보관한다. 굽힘 시점을 예측하지 않는다."""
from collections import deque
import math


class StablePointerHistory:
    def __init__(self, window=0.22, max_age=0.25, tolerance=12.0):
        self.window, self.max_age, self.tolerance = window, max_age, tolerance
        self.records = deque(maxlen=60)

    def clear(self):
        self.records.clear()

    def append(self, timestamp, position):
        if position is None:
            return
        if self.records and timestamp == self.records[-1][0]:
            self.records[-1] = (timestamp, tuple(position))
        else:
            self.records.append((timestamp, tuple(position)))
        while self.records and timestamp - self.records[0][0] > self.window + 0.001:
            self.records.popleft()

    def anchor(self, timestamp):
        if len(self.records) < 3 or not 0 <= timestamp - self.records[-1][0] <= self.max_age:
            return None
        if self.records[-1][0] - self.records[0][0] < 0.06:
            return None
        latest = self.records[-1][1]
        if any(math.dist(latest, p) > self.tolerance for _, p in self.records):
            return None
        return latest

    def latest(self, timestamp):
        """고정 진입에는 마지막 표시 좌표를 쓴다. 이동 중 흔들림 때문에 진입을 막지 않는다."""
        if self.records and 0 <= timestamp - self.records[-1][0] <= self.max_age:
            return self.records[-1][1]
        return None
