"""떨림 제거: 1€ 필터 (Casiez, Roussel, Vogel, CHI 2012) 직접 구현.

천천히 움직일 땐 차단 주파수를 낮춰 떨림을 강하게 줄이고,
빠르게 움직일 땐 차단 주파수를 높여 지연을 줄인다.
"""
import math


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        if self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        self.t = t
        dx = (x - self.x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx           # 속도도 저역 통과
        cutoff = self.min_cutoff + self.beta * abs(self.dx)  # 빠를수록 차단 주파수 상승
        a = _alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


class OneEuro2D:
    """x, y 에 각각 1€ 필터."""

    def __init__(self, **kw):
        self.fx, self.fy = OneEuroFilter(**kw), OneEuroFilter(**kw)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)
