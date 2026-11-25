"""이동, 두 손가락 고정, 단일 굽힘 클릭, 동시 굽힘 해제 상태 머신."""
from enum import Enum, auto
import math

GESTURE_POLICY = "two_finger_lock_v6"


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
                 unlock_time=0.24, rearm_time=0.12, max_gap=0.25, resume_time=0.12,
                 lock_timeout=0.8):
        self.prepare_time, self.lock_time = prepare_time, lock_time
        self.click_time, self.unlock_time = click_time, unlock_time
        self.rearm_time, self.max_gap = rearm_time, max_gap
        self.resume_time = resume_time
        self.lock_timeout = lock_timeout
        self.reset()

    def reset(self):
        self.state = GestureState.MOVE
        self.last_time = self.move_since = self.both_since = None
        self.pending_since = self.last_certain = None
        self.pending_frames = 0
        self.resume_frames = 0
        self.target_uncertain = False
        self.ready = False
        self.lock_started = None
        self.effective_states = None
        self.pose_rule = "categorical"

    @property
    def holding(self):
        return self.state not in (GestureState.MOVE, GestureState.UNLOCK)

    @property
    def phase(self):
        if self.state == GestureState.MOVE:
            return "MOVE"
        if self.state == GestureState.LOCK_PENDING:
            return "LOCKING"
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
        self.effective_states = None
        self.pose_rule = "missing"

    def _locked_pose(self, states, metrics):
        """고정 후에만 초기 굽힘과 다른 손가락의 부분 동반 굽힘을 구분한다."""
        if (metrics is None or len(metrics) < 2 or any(m is None or len(m) != 2
                or not all(math.isfinite(v) for v in m) for m in metrics[:2])):
            return states
        index, middle = metrics[:2]
        if all(s in ("extended", "transition") and m[0] >= 135 and m[1] >= 1.04
               for s, m in zip(states[:2], metrics[:2])):
            # 이미 고정 진입을 시작한 뒤에는 같은 펴짐 유지 기준으로 준비를
            # 확인한다. 145도 경계에서 계속 LOCKING에 갇히지 않게 한다.
            return ("extended", "extended", *states[2:])
        if states[:2] == ("bent", "bent"):
            deep = lambda m: m[0] <= 90 or m[1] <= 1.04
            if (self.state not in (GestureState.LEFT_PENDING, GestureState.RIGHT_PENDING)
                    or all(deep(m) for m in metrics[:2])):
                # 두 손가락 해제가 시작된 뒤에는 부분 굽힘 보완으로 클릭
                # 후보에 되돌아가지 않는다.
                return states
        def closing(state, measurement):
            return state == "bent" or (state == "transition"
                                      and measurement[0] <= 125 and measurement[1] <= 1.16)

        def retained(state, measurement):
            # 펴짐 분류의 최소 길이 비율은 1.06이다. 더 큰 1.10을 요구하면
            # 실제로 펴진 짧은 손가락이나 경계 자세가 클릭 준비를 취소한다.
            return (state == "extended"
                    or state == "transition" and measurement[0] >= 125 and measurement[1] >= 1.04
                    or measurement[0] >= 90 and measurement[1] >= 1.10)

        left = closing(states[0], index) and retained(states[1], middle)
        right = closing(states[1], middle) and retained(states[0], index)
        if left and right:
            # 누가 먼저 접혔는지 모호하면 새 클릭 방향을 추정하지 않는다.
            left, right = self.state == GestureState.LEFT_PENDING, self.state == GestureState.RIGHT_PENDING
        if left:
            return ("bent", "extended", *states[2:])
        if right:
            return ("extended", "bent", *states[2:])
        return states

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

    def update(self, states, timestamp, can_lock=False, metrics=None):
        if self.last_time is not None and timestamp <= self.last_time:
            return None
        if self.last_time is not None and timestamp - self.last_time > self.max_gap:
            self.missing()
        self.last_time = timestamp
        if (states is None or len(states) != 4
                or any(s not in ("extended", "transition", "bent") for s in states[:2])):
            self.missing()
            return None
        effective = self._locked_pose(states, metrics) if self.holding else states
        self.effective_states = effective
        self.pose_rule = "target_bend_companion_retained" if effective != states else "categorical"
        states = effective
        index, middle = states[:2]
        moving = (index, middle) == ("extended", "bent")
        both = (index, middle) == ("extended", "extended")
        closed = (index, middle) == ("bent", "bent")

        if self.state == GestureState.UNLOCK:
            if index == "extended" and middle != "extended":
                if self.move_since is None:
                    self.move_since, self.resume_frames = timestamp, 1
                else:
                    self.resume_frames += 1
                if self.resume_frames >= 3 and timestamp - self.move_since >= self.resume_time:
                    self.state = GestureState.MOVE
                    # 복귀 확인 시간을 다음 고정의 준비 시간으로 재사용하지 않는다.
                    self.move_since = timestamp if moving else None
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
                self.lock_started = timestamp
                self.both_since = timestamp if both else None
                self.pending_frames = 1 if both else 0
                return "lock"
            else:
                self.move_since = None
            return None
        if self.state == GestureState.LOCK_PENDING:
            if (moving or closed or index == "bent"
                    or timestamp - self.lock_started >= self.lock_timeout):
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
