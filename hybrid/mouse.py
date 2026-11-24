"""신선한 추적 결과만 사용해 포인터 이동과 클릭을 연결한다. 백엔드는 주입 가능하다."""
import math
import time

from hybrid.gestures import FlexClickGesture
from pointer.filters import OneEuro2D


class MouseController:
    def __init__(self, backend, map_point, clock=None, stale_after=0.15):
        self.backend, self.map_point = backend, map_point
        self.clock = clock or time.perf_counter
        self.stale_after = stale_after
        self.gesture = FlexClickGesture()
        self.filter = OneEuro2D(min_cutoff=1.0, beta=0.007)
        self.enabled = True
        self.error = None
        self.reset()

    def reset(self):
        self.gesture.reset()
        self.filter.reset()
        self.last_sample = self.position = None

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.error = None
        self.reset()

    def update(self, sample, allowed=True):
        timestamp, tip, states = sample
        age = self.clock() - timestamp
        if (not self.enabled or not allowed or not 0 <= age <= self.stale_after
                or tip is None or states is None or len(states) != 4
                or not all(math.isfinite(v) for v in tip)):
            self.reset()
            return
        if timestamp == self.last_sample:
            return  # 60Hz UI에서 같은 카메라 샘플을 반복 처리하지 않는다.
        if self.last_sample is not None and timestamp < self.last_sample:
            self.reset()
        self.last_sample = timestamp
        try:
            if (states[0] == "extended" and states[1] in ("extended", "bent")
                    and states[2:] == ("bent", "bent")):
                point = self.map_point(tip)
                if not all(math.isfinite(v) for v in point):
                    self.reset()
                    return
                self.position = self.filter(*point, timestamp)
                self.backend.move_to(*(round(v) for v in self.position))
            button = self.gesture.update(states, timestamp)
            if button is not None and self.position is not None:
                # 굽힐 때 따라 내려가지 않도록 마지막 준비 자세의 위치에서 클릭한다.
                self.backend.click(button)
        except (OSError, RuntimeError, ValueError) as e:
            self.enabled = False
            self.error = str(e)
            self.reset()
