"""평상시 최신 손끝을 즉시 반영하고 고정/손실 뒤 복귀 때만 이동량을 제한한다."""
import math


class CursorMotion:
    def __init__(self, max_speed=2400.0):
        self.max_speed = max_speed
        self.reset()

    def reset(self):
        self.position = self.target = None
        self.rendered = None
        self.recovering = self.resume_pending = False

    def stop(self, now, position=None):
        if position is not None:
            self.position = tuple(position)
        self.target = self.position
        self.rendered = now
        self.recovering = self.resume_pending = self.position is not None

    def aim(self, point, timestamp, now):
        self.render(now)
        if self.resume_pending:
            self.recovering, self.resume_pending = True, False
        if self.position is None:
            self.position = tuple(point)
        self.target = tuple(point)
        if not self.recovering:
            self.position = self.target
        self.rendered = now

    def render(self, now):
        if self.position is None or self.target is None:
            return self.position
        dt = max(0.0, min(0.05, now - self.rendered))
        desired = self.target
        distance = math.dist(self.position, desired)
        fraction = min(1.0, self.max_speed * dt / distance) if self.recovering and distance else 1.0
        self.position = tuple(a + (b - a) * fraction for a, b in zip(self.position, desired))
        self.rendered = now
        if not self.resume_pending and math.dist(self.position, self.target) <= 1:
            self.recovering = False
        return self.position
