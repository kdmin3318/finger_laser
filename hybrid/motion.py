"""카메라 샘플 사이를 짧게 보간하고 복귀 시 한 번의 큰 위치 변경을 제한한다."""
import math


class CursorMotion:
    def __init__(self, max_speed=2400.0):
        self.max_speed = max_speed
        self.reset()

    def reset(self):
        self.position = self.target = self.origin = None
        self.started = self.rendered = self.sample_time = None
        self.duration = 0.03
        self.recovering = self.resume_pending = False

    def stop(self, now, position=None):
        if position is not None:
            self.position = tuple(position)
        self.target = self.origin = self.position
        self.started = self.rendered = now
        self.recovering = self.resume_pending = self.position is not None

    def aim(self, point, timestamp, now):
        self.render(now)
        if self.resume_pending:
            self.recovering, self.resume_pending = True, False
        if self.position is None:
            self.position = tuple(point)
        if self.sample_time is not None:
            self.duration = min(0.04, max(0.008, timestamp - self.sample_time))
        self.origin, self.target = self.position, tuple(point)
        self.started = self.rendered = now
        self.sample_time = timestamp

    def render(self, now):
        if self.position is None or self.target is None:
            return self.position
        dt = max(0.0, min(0.05, now - self.rendered))
        alpha = min(1.0, max(0.0, (now - self.started) / self.duration))
        desired = tuple(a + (b - a) * alpha for a, b in zip(self.origin, self.target))
        distance = math.dist(self.position, desired)
        fraction = min(1.0, self.max_speed * dt / distance) if self.recovering and distance else 1.0
        self.position = tuple(a + (b - a) * fraction for a, b in zip(self.position, desired))
        self.rendered = now
        if not self.resume_pending and math.dist(self.position, self.target) <= 1:
            self.recovering = False
        return self.position
