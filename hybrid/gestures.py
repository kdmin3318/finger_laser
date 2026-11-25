"""이동, 두 손가락 고정, 단일 굽힘 클릭, 동시 굽힘 해제 상태 머신."""
from enum import Enum, auto
import math

GESTURE_POLICY = "two_finger_lock_v9"


class GestureState(Enum):
    MOVE = auto()
    LOCK_PENDING = auto()
    LOCKED = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    UNLOCK_PENDING = auto()
    UNLOCK = auto()


class LockClickGesture:
    def __init__(self, prepare_time=0.12, lock_time=0.12,
                 unlock_time=0.24, rearm_time=0.12, max_gap=0.25, resume_time=0.12,
                 lock_timeout=0.8):
        self.prepare_time, self.lock_time = prepare_time, lock_time
        self.unlock_time = unlock_time
        self.rearm_time, self.max_gap = rearm_time, max_gap
        self.resume_time = resume_time
        self.lock_timeout = lock_timeout
        self.reset()

    def reset(self):
        self.state = GestureState.MOVE
        self.last_time = self.move_since = self.both_since = None
        self.pending_since = None
        self.pending_frames = 0
        self.resume_frames = 0
        self.ready = False
        self.lock_started = None
        self.effective_states = None
        self.pose_rule = "categorical"
        self.ready_recovery_until = None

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

    def missing(self, allow_recovery=False):
        """실패 프레임은 클릭하지 않는다. 짧은 손실 전의 미사용 준비만 복구할 수 있다."""
        if not allow_recovery:
            self.ready_recovery_until = None
        elif self.ready and self.holding and self.last_time is not None:
            self.ready_recovery_until = self.last_time + self.max_gap
        if self.state == GestureState.LOCK_PENDING:
            self.state = GestureState.UNLOCK
        elif self.holding:
            self.state = GestureState.LOCKED
        self.ready = False
        self.move_since = self.both_since = self.pending_since = None
        self.pending_frames = 0
        self.resume_frames = 0
        self.effective_states = None
        self.pose_rule = "missing"

    def _locked_pose(self, states, metrics):
        """실제 bent는 유지하고, 다른 손가락의 유효한 transition만 보완한다."""
        if (metrics is None or len(metrics) < 2 or any(m is None or len(m) != 2
                or not all(math.isfinite(v) for v in m) for m in metrics[:2])):
            return states
        if all(s in ("extended", "transition") and m[0] >= 135 and m[1] >= 1.04
               for s, m in zip(states[:2], metrics[:2])):
            # 이미 고정 진입을 시작한 뒤에는 같은 펴짐 유지 기준으로 준비를
            # 확인한다. 145도 경계에서 계속 LOCKING에 갇히지 않게 한다.
            return ("extended", "extended", *states[2:])
        if states[:2] == ("bent", "bent"):
            # 두 손가락 접기는 항상 해제다. 진행 중인 단일 클릭 후보나
            # 손가락 길이 보완이 이 관측을 한 손가락 접기로 바꾸지 않는다.
            return states
        # 실제 bent만 클릭으로 사용한다. 다른 손가락의 유효한 transition은
        # 관측 실패와 구분하되, 둘 다 bent이면 위에서 이미 해제를 우선한다.
        left = states[0] == "bent" and states[1] in ("extended", "transition")
        right = states[1] == "bent" and states[0] in ("extended", "transition")
        if left:
            return ("bent", "extended", *states[2:])
        if right:
            return ("extended", "bent", *states[2:])
        return states

    def _pending(self, state, timestamp, duration):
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
        if self.ready_recovery_until is not None:
            self.ready = self.state == GestureState.LOCKED and timestamp <= self.ready_recovery_until
            self.ready_recovery_until = None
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
            elif can_lock and (both or (index == "extended" and middle == "transition"
                  and self.move_since is not None
                  and timestamp - self.move_since >= self.prepare_time)):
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
        if self.state == GestureState.UNLOCK_PENDING:
            self.ready, self.state = False, GestureState.LOCKED
            return None
        if not self.ready:
            return None
        if (index, middle) not in (("bent", "extended"), ("extended", "bent")):
            return None
        button = "left" if index == "bent" else "right"
        self.ready = False
        self.state = GestureState.LEFT_CLICK if button == "left" else GestureState.RIGHT_CLICK
        return button
