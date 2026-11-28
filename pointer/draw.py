"""판서 제스처: 꼬집어서 펜을 내리고, 꼬집은 채로 움직여 그리고, 벌리면 뗀다. 주먹을 쥐고 있으면 지운다.

펜 내리기는 꼬집기 클릭과 같은 순서(검지를 세운 채 엄지 벌림 -> 붙임)를 그대로 쓴다. 클릭 대신
그 순간의 레이저 위치에서 선이 시작된다. 좌표 계산(화면 대응, 평활)은 앱이 맡고 여기서는 상태만 정한다.
"""
from math import dist

from .pinch import PinchGesture


class DrawGesture:
    RELEASE = 0.9         # 손끝 거리가 벌렸을 때의 이 비율 이상으로 돌아오면 검지를 편 것(펜 뗌)
    RELEASE_FRAMES = 2
    LOST_FRAMES = 4       # 손을 연속 이만큼 놓치면 펜을 뗀다(짧은 번짐은 버틴다)
    # 손끝 거리 / 손바닥 반경이 이보다 작고 손가락이 0개면 주먹. 실측: 주먹 1.5~1.8, 꼬집은 손 2.3~2.7
    FIST_REACH = 2.0
    ERASE_HOLD = 0.6      # 주먹을 이 시간(s) 유지하면 전부 지운다

    def __init__(self):
        self.pinch = PinchGesture()
        self.pen = False
        self.last_seq = None
        self._reset_counters()
        self.fist_since = None
        self.erase_armed = True   # 한 번 지운 뒤에는 주먹을 풀어야 다시 지운다

    def _reset_counters(self):
        self.lost = self.release = 0

    @property
    def anchor(self):
        """펜을 내리기 직전 고정된 점(검지를 접기 시작한 뒤부터)."""
        return self.pinch.anchor

    def _pen_up(self):
        self.pen = False
        self._reset_counters()
        self.pinch.cancel()
        return ("up",)

    def update(self, frame, now, dot, enabled=True):
        """반환: ("down", (x, y)) 펜 내림, ("up",) 펜 뗌, ("erase",) 전부 지우기, 그 외 None."""
        if not enabled or frame is None or not 0 <= now - frame.time < PinchGesture.MAX_AGE:
            self.fist_since = None
            if self.pen:
                return self._pen_up()
            self.pinch.cancel()
            return None
        if self.pen:
            if frame.seq == self.last_seq:
                return None
            if self.last_seq is not None and frame.seq != self.last_seq + 1:
                return self._pen_up()   # 프레임 누락: 그 사이 손이 어디 있었는지 모른다
            self.last_seq = frame.seq
            return self._while_drawing(frame)

        # 펜이 올라간 상태: 주먹 지우기와 꼬집기(펜 내리기)를 본다
        new = frame.seq != self.last_seq
        self.last_seq = frame.seq
        if new and self._fist(frame):
            if self.fist_since is None:
                self.fist_since = frame.time
            if self.erase_armed and frame.time - self.fist_since >= self.ERASE_HOLD:
                self.erase_armed = False
                self.pinch.cancel()
                return ("erase",)
        elif new:
            self.fist_since, self.erase_armed = None, True
        start = self.pinch.update(frame, now, dot, enabled)
        if start is not None:
            self.pen = True
            self.fist_since = None
            self._reset_counters()
            # 꼬집은 손은 주먹과 비슷하다. 펜을 뗀 직후 그 손이 주먹으로 보여도, 한 번 풀기 전에는 지우지 않는다
            self.erase_armed = False
            return ("down", start)
        return None

    def _while_drawing(self, frame):
        if frame.palm is None or frame.tip is None:
            self.lost += 1
            return self._pen_up() if self.lost >= self.LOST_FRAMES else None
        self.lost = 0
        if frame.open or frame.fingers >= 3:
            return self._pen_up()
        cx, cy, r = frame.palm
        reach = dist(frame.tip, (cx, cy))
        # 엄지를 다시 벌리거나(손가락 2개) 검지를 펴면 꼬집기를 푼 것
        if frame.fingers == 2 or reach >= self.RELEASE * self.pinch.open_reach:
            self.release += 1
            if self.release >= self.RELEASE_FRAMES:
                return self._pen_up()
        else:
            self.release = 0
        return None

    def _fist(self, frame):
        if frame.palm is None or frame.fingers != 0 or frame.tip is None or frame.open:
            return False
        cx, cy, r = frame.palm
        return dist(frame.tip, (cx, cy)) < self.FIST_REACH * r
