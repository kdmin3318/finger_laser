"""이동, 두 손가락 고정, 단일 굽힘 클릭, 동시 굽힘 해제 상태 머신."""
from enum import Enum, auto


class GestureState(Enum):
    MOVE = auto()
    LOCK_PENDING = auto()
    LOCKED = auto()
    LEFT_PENDING = auto()
    RIGHT_PENDING = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    UNLOCK_PENDING = auto()
    UNLOCK = auto()


class LockClickGesture:
    def __init__(self, prepare_time=0.12, lock_time=0.12, click_time=0.20,
                 unlock_time=0.24, rearm_time=0.12, max_gap=0.25, resume_time=0.12):
        self.prepare_time, self.lock_time = prepare_time, lock_time
        self.click_time, self.unlock_time = click_time, unlock_time
        self.rearm_time, self.max_gap = rearm_time, max_gap
        self.resume_time = resume_time
        self.reset()

    def reset(self):
        self.state = GestureState.MOVE
        self.last_time = self.move_since = self.both_since = None
        self.pending_since = self.last_certain = None
        self.pending_frames = 0
        self.resume_frames = 0
        self.target_uncertain = False
        self.ready = False

    @property
    def holding(self):
        return self.state not in (GestureState.MOVE, GestureState.UNLOCK)

    @property
    def phase(self):
        if self.state == GestureState.MOVE:
            return "MOVE"
        if self.state in (GestureState.UNLOCK, GestureState.UNLOCK_PENDING):
            return "UNLOCK"
        if self.state == GestureState.LEFT_CLICK:
            return "LEFT CLICK"
        if self.state == GestureState.RIGHT_CLICK:
            return "RIGHT CLICK"
        return "LOCKED"

    def missing(self):
        """검출 실패는 조작으로 변환하지 않고 고정을 유지하며 재준비를 요구한다."""
        if self.state == GestureState.LOCK_PENDING:
            self.state = GestureState.UNLOCK
        elif self.holding:
            self.state = GestureState.LOCKED
        self.ready = False
        self.move_since = self.both_since = self.pending_since = self.last_certain = None
        self.pending_frames = 0
        self.resume_frames = 0
        self.target_uncertain = False

    def _pending(self, state, timestamp, duration):
        if (self.target_uncertain and self.state == state and self.last_certain is not None
                and timestamp - self.last_certain > 0.09):
            self.pending_since, self.pending_frames = timestamp, 0
        self.target_uncertain = False
        self.last_certain = timestamp
        if self.state != state:
            self.state, self.pending_since, self.pending_frames = state, timestamp, 1
            return False
        self.pending_frames += 1
        return self.pending_frames >= 3 and timestamp - self.pending_since >= duration

    def update(self, states, timestamp, can_lock=False):
        if self.last_time is not None and timestamp <= self.last_time:
            return None
        if self.last_time is not None and timestamp - self.last_time > self.max_gap:
            self.missing()
        self.last_time = timestamp
        if (states is None or len(states) != 4
                or any(s not in ("extended", "transition", "bent") for s in states[:2])):
            self.missing()
            return None
        index, middle = states[:2]
        moving = (index, middle) == ("extended", "bent")
        both = (index, middle) == ("extended", "extended")
        closed = (index, middle) == ("bent", "bent")

        if self.state == GestureState.UNLOCK:
            if moving:
                if self.move_since is None:
                    self.move_since, self.resume_frames = timestamp, 1
                else:
                    self.resume_frames += 1
                if self.resume_frames >= 3 and timestamp - self.move_since >= self.resume_time:
                    self.state = GestureState.MOVE
            else:
                self.move_since, self.resume_frames = None, 0
            return None
        if self.state == GestureState.MOVE:
            if moving:
                if self.move_since is None:
                    self.move_since = timestamp
            elif (index == "extended" and middle in ("transition", "extended")
                  and self.move_since is not None
                  and timestamp - self.move_since >= self.prepare_time and can_lock):
                self.state = GestureState.LOCK_PENDING
                self.both_since = timestamp if both else None
                self.pending_frames = 1 if both else 0
                return "lock"
            else:
                self.move_since = None
            return None
        if self.state == GestureState.LOCK_PENDING:
            if moving or closed or index == "bent":
                self.reset()
                self.state = GestureState.UNLOCK
                self.last_time = timestamp
                return "cancel_lock"
            if both:
                if self.both_since is None:
                    self.both_since, self.pending_frames = timestamp, 0
                self.pending_frames += 1
                if self.pending_frames >= 3 and timestamp - self.both_since >= self.lock_time:
                    self.state, self.ready = GestureState.LOCKED, True
                    self.both_since = None
            else:
                self.both_since, self.pending_frames = None, 0
            return None

        # 양손가락 굽힘은 클릭 후보보다 우선한다. 유효 관측 3회와 확인 시간을 요구한다.
        if closed:
            self.ready, self.both_since = False, None
            if self._pending(GestureState.UNLOCK_PENDING, timestamp, self.unlock_time):
                self.state = GestureState.UNLOCK
                self.move_since, self.resume_frames = None, 0
                return "unlock"
            return None
        if both:
            if self.state not in (GestureState.LOCKED, GestureState.LEFT_CLICK, GestureState.RIGHT_CLICK):
                self.ready = False
                self.state = GestureState.LOCKED
            if self.both_since is None:
                self.both_since, self.pending_frames = timestamp, 1
            else:
                self.pending_frames += 1
            if self.pending_frames >= 3 and timestamp - self.both_since >= self.rearm_time:
                self.ready, self.state = True, GestureState.LOCKED
            return None
        self.both_since = None
        if "transition" in (index, middle):
            target_only = ((self.state == GestureState.LEFT_PENDING and (index, middle) == ("transition", "extended"))
                           or (self.state == GestureState.RIGHT_PENDING and (index, middle) == ("extended", "transition")))
            if target_only and self.last_certain is not None and timestamp - self.last_certain <= 0.09:
                # 잠깐 모호해진 접는 손가락은 후보를 유지하되 클릭/확인 표본은 추가하지 않는다.
                self.target_uncertain = True
                return None
            # 다른 손가락도 접히기 시작하면 단일 클릭 후보를 취소한다.
            single = ((index, middle) == ("transition", "extended")
                      and self.state != GestureState.RIGHT_PENDING
                      or (index, middle) == ("extended", "transition")
                      and self.state != GestureState.LEFT_PENDING)
            if not single:
                self.ready = False
            self.state = GestureState.LOCKED
            return None
        if self.state == GestureState.UNLOCK_PENDING:
            self.ready, self.state = False, GestureState.LOCKED
            return None
        if not self.ready:
            return None
        button = "left" if (index, middle) == ("bent", "extended") else "right"
        pending = GestureState.LEFT_PENDING if button == "left" else GestureState.RIGHT_PENDING
        if self.state in (GestureState.LEFT_PENDING, GestureState.RIGHT_PENDING) and self.state != pending:
            self.ready, self.state = False, GestureState.LOCKED
            return None
        if self._pending(pending, timestamp, self.click_time):
            self.ready = False
            self.state = GestureState.LEFT_CLICK if button == "left" else GestureState.RIGHT_CLICK
            return button
        return None
