"""작은 떨림은 짧게 평활하고 빠른 이동은 빨리 따라간다. 복귀 이동량은 제한한다."""
import math


class CursorMotion:
    def __init__(self, max_speed=2400.0, direct=False):
        self.max_speed = max_speed
        self.direct = direct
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
        if self.direct:
            # 영상 위 손끝 일치는 복귀 때도 같은 프레임의 현재 좌표를 쓴다.
            # 이전 위치에서 보간하면 손끝과 마우스/레이저가 서로 떨어진다.
            self.position = self.target = tuple(point)
            self.rendered = now
            self.recovering = self.resume_pending = False
            return
        self.render(now)
        if self.resume_pending:
            self.recovering, self.resume_pending = True, False
        if self.position is None:
            self.position = tuple(point)
        self.target = tuple(point)
        if not self.recovering:
            # 새 표본을 받은 갱신에서도 바로 반응한다. 다음 카메라 프레임을 기다리지 않는다.
            self._advance(0.012)
        self.rendered = now

    def render(self, now):
        if self.position is None or self.target is None:
            return self.position
        dt = max(0.0, min(0.05, now - self.rendered))
        self._advance(dt)
        self.rendered = now
        if not self.resume_pending and math.dist(self.position, self.target) <= 1:
            self.recovering = False
        return self.position

    def _advance(self, dt):
        distance = math.dist(self.position, self.target)
        if self.recovering:
            fraction = min(1.0, self.max_speed * dt / distance) if distance else 1.0
        else:
            # 여러 프레임을 쌓지 않고 목표까지 거리가 클수록 응답 시간을 줄인다.
            tau = max(0.008, 0.035 / (1.0 + distance / 12.0))
            fraction = 1.0 - math.exp(-dt / tau) if dt > 0 else 0.0
            if distance <= 0.5:
                fraction = 1.0
        self.position = tuple(a + (b - a) * fraction for a, b in zip(self.position, self.target))
