"""판서 제스처: 꼬집어서 펜을 내리고, 꼬집은 채로 움직여 그리고, 벌리면 뗀다. 주먹을 쥐고 있으면 지운다.

펜 내리기는 꼬집기 클릭과 같은 순서(검지로 조준 -> 엄지 벌림 -> 모음)를 그대로 쓴다. 클릭 대신
그 순간의 레이저 위치에서 선이 시작된다. 좌표 계산(화면 대응, 평활)은 앱이 맡고 여기서는 상태만 정한다.
"""
from math import dist

from .pinch import PinchGesture


class DrawGesture:
    RELEASE_GAP = 1.3     # 두 끝 사이 거리 / 손바닥 반경이 이보다 크면 꼬집기를 푼 것
    RELEASE_FRAMES = 2
    LOST_FRAMES = 4       # 손을 연속 이만큼 놓치면 펜을 뗀다(짧은 번짐은 버틴다)
    OPEN_FINGERS = 3      # 손을 펴면 바로 뗀다
    FIST_REACH = 1.5      # 손 윤곽 맨 위가 손바닥 중심에서 반경의 이 배 안쪽이면 주먹
    ERASE_HOLD = 0.6      # 주먹을 이 시간(s) 유지하면 전부 지운다

    def __init__(self):
        self.pinch = PinchGesture()
        self.pen = False
        self.last_seq = None
        self._reset_counters()
        self.fist_since = None
        self.erase_armed = True   # 한 번 지운 뒤에는 주먹을 풀어야 다시 지운다

    def _reset_counters(self):
        self.lost = self.release = self.opened = 0

    @property
    def anchor(self):
        """펜을 내리기 직전 고정된 조준점(꼬집기 진행 중일 때만)."""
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
            # PinchGesture 는 클릭 뒤 다음 프레임을 새 조준으로 보도록 last_seq 를 이미 기록했다
            return ("down", start)
        return None

    def _while_drawing(self, frame):
        if frame.palm is None:
            self.lost += 1
            return self._pen_up() if self.lost >= self.LOST_FRAMES else None
        self.lost = 0
        cx, cy, r = frame.palm
        if frame.fingers >= self.OPEN_FINGERS:
            return self._pen_up()
        if frame.pair is not None and dist(*frame.pair) / r >= self.RELEASE_GAP:
            self.release += 1
            if self.release >= self.RELEASE_FRAMES:
                return self._pen_up()
        else:
            self.release = 0
        return None

    def _fist(self, frame):
        if frame.palm is None or frame.pair is not None or frame.fingers != 0 or frame.tip is None:
            return False
        cx, cy, r = frame.palm
        return dist(frame.tip, (cx, cy)) < self.FIST_REACH * r
