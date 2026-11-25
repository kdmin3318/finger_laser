"""이동 출력과 고정 좌표를 분리한다. 고정 중 검출기/보간기는 좌표를 쓰지 못한다."""
import math
import time

from hybrid.coordinates import normalized_point
from hybrid.gestures import GestureState, LockClickGesture
from hybrid.history import StablePointerHistory
from hybrid.motion import CursorMotion
from hybrid.tracking import TRACKING_GRACE, TrackingSample


class MouseController:
    def __init__(self, backend, map_point, clock=None, stale_after=TRACKING_GRACE, direct=False):
        self.backend, self.map_point = backend, map_point
        self.clock = clock or time.perf_counter
        self.stale_after = stale_after
        self.gesture = LockClickGesture()
        self.motion = CursorMotion(direct=direct)
        self.history = StablePointerHistory()
        self.click_counts = {"left": 0, "right": 0}
        self.last_click_position = None
        self.enabled, self.error, self.click_error = True, None, None
        self.reset()

    def reset(self):
        self.gesture.reset()
        self.motion.reset()
        self.history.clear()
        self.last_sample = self.output_position = self.click_anchor = None
        self.last_valid_time = None
        self.sample_age_ms = None
        self.finger_states = None
        self.lock_anchor_kind = None
        self.can_coast = self.sample_moving = False
        self.tracking_state, self.rejection_reason = "idle", None

    @property
    def position(self):
        return self.click_anchor if self.gesture.holding else self.motion.position

    def set_enabled(self, enabled):
        self.enabled, self.error, self.click_error = enabled, None, None
        self.reset()

    def release_lock(self):
        """검출 상태와 무관한 수동 해제. 다음 유효 이동도 기존 위치에서 이어간다."""
        anchor = self.output_position
        self.reset()
        if anchor is not None:
            self.motion.stop(self.clock(), anchor)
            self.output_position = anchor
        self.tracking_state = "uncertain"

    @property
    def instruction(self):
        if self.gesture.state == GestureState.UNLOCK:
            return "검지만 펴서 잠깐 유지하면 이동 재개"
        if self.gesture.state == GestureState.UNLOCK_PENDING:
            return "두 손가락을 접은 채 잠깐 유지하면 고정 해제 · F3: 즉시 해제"
        if self.gesture.state == GestureState.LOCK_PENDING:
            return "검지와 중지를 모두 펴서 고정 확정"
        if self.gesture.holding:
            return ("검지만 접기: 좌클릭 / 중지만 접기: 우클릭 · 둘 다 접기/F3: 고정 해제"
                    if self.gesture.ready else "검지와 중지를 모두 펴서 클릭 준비 · F3: 고정 해제")
        return "중지를 추가로 펴서 고정" if self.history.latest(self.last_sample) is not None else "검지만 펴서 이동한 뒤 중지를 추가로 펴세요"

    def update(self, sample, allowed=True):
        if not self.enabled or not allowed:
            self.reset()
            return
        if not isinstance(sample, TrackingSample):
            sample = TrackingSample(*sample)
        now = self.clock()
        try:
            age = now - sample.timestamp
            self.sample_age_ms = age * 1000
            fresh_tip = 0 <= age <= self.stale_after and normalized_point(sample.pointer_tip)
            locked_pose = (self.gesture.holding and self.gesture.state != GestureState.LOCK_PENDING
                           and sample.status == "pose_only" and sample.source == "held"
                           and sample.rejection == "isolated_tip_jump"
                           and normalized_point(sample.raw_mediapipe)
                           and sample.metrics is not None and len(sample.metrics) >= 2
                           and all(m is not None and len(m) == 2 and all(math.isfinite(v) for v in m)
                                   for m in sample.metrics[:2]))
            if (not fresh_tip or sample.states is None or len(sample.states) != 4
                    or sample.status != "tracked" and not locked_pose):
                self._missing(sample, now, fresh_tip)
                self._render(now)
                return
            if sample.timestamp == self.last_sample:
                self._render(now)
                if self.sample_moving:
                    self.history.append(sample.timestamp, self.output_position)
                return
            if self.last_sample is not None and sample.timestamp < self.last_sample:
                self.gesture.missing()
                self.history.clear()
                self.motion.stop(now)
                return
            self.last_sample, self.last_valid_time = sample.timestamp, now
            self.finger_states = sample.states
            self.rejection_reason = None
            self.sample_moving = False
            stable_anchor = self.history.anchor(sample.timestamp)
            anchor = stable_anchor or self.history.latest(sample.timestamp)
            if (anchor is None and self.gesture.state == GestureState.MOVE
                    and sample.states[:2] == ("extended", "extended")):
                # 처음부터 두 손가락을 편 손도 현재 검지 위치에서 고정할 수 있다.
                # 확정된 고정에서는 이 좌표 변환을 호출하지 않는다.
                anchor = self.map_point(sample.pointer_tip)
                if anchor is None or not all(math.isfinite(v) for v in anchor):
                    self._reject_mapping(now)
                    return
                anchor = tuple(round(v) for v in anchor)
            middle_observed = sample.metrics is None or sample.metrics[1] is not None
            if not middle_observed and self.gesture.state == GestureState.LOCK_PENDING:
                # 검지는 보이지만 중지만 잘린 경우, 미확정 고정에 갇히지 않는다.
                # 이미 확정한 고정은 그대로 유지한다.
                self.gesture.reset()
            event = self.gesture.update(sample.states, sample.timestamp,
                                        can_lock=anchor is not None and middle_observed, metrics=sample.metrics)
            if event == "lock":
                self.click_anchor = anchor
                self.lock_anchor_kind = ("stable_display" if stable_anchor is not None
                                         else "latest_display" if self.history.latest(sample.timestamp) is not None
                                         else "current_index")
                self.motion.stop(now, anchor)
                self.history.clear()
            if not self.gesture.holding and self.click_anchor is not None:
                self.motion.stop(now, self.click_anchor)
                self.click_anchor = None
                self.lock_anchor_kind = None
                self.history.clear()
            if self.gesture.holding:
                self.tracking_state = "locked"
                self.can_coast = False
                # 이 분기에서는 map_point, aim, render를 호출하지 않는다.
                self._render(now)
            else:
                moving = (self.gesture.state == GestureState.MOVE
                          and sample.states[0] in ("extended", "transition")
                          and sample.states[1] != "extended")
                self.can_coast = moving
                if moving:
                    point = self.map_point(sample.pointer_tip)
                    if point is None or not all(math.isfinite(v) for v in point):
                        self._reject_mapping(now)
                        return
                    self.rejection_reason = None
                    self.motion.aim(point, sample.timestamp, now)
                    self.tracking_state = "tracking"
                    self.sample_moving = sample.states[:2] == ("extended", "bent")
                else:
                    self.motion.stop(now)
                    self.tracking_state = "uncertain"
                self._render(now)
                if self.sample_moving:
                    self.history.append(sample.timestamp, self.output_position)
                else:
                    self.history.clear()
            if event in ("left", "right") and self.click_anchor is not None:
                self.backend.move_to(*self.click_anchor)
                try:
                    self.backend.click(event)
                except (OSError, RuntimeError, ValueError) as exc:
                    self.click_error = str(exc)
                else:
                    self.click_error = None
                    self.click_counts[event] += 1
                    self.last_click_position = self.click_anchor
        except (OSError, RuntimeError, ValueError) as exc:
            self.enabled, self.error = False, str(exc)
            self.reset()

    def _missing(self, sample, now, fresh_tip):
        self.finger_states = None
        age = now - sample.timestamp
        self.rejection_reason = ("future_sample" if age < 0 else "stale_sample" if age > self.stale_after
                                 else "invalid_camera_coordinate" if not normalized_point(sample.pointer_tip)
                                 else "missing_finger_states" if sample.states is None or len(sample.states) != 4
                                 else "tracking_" + sample.status)
        self.history.clear()
        self.sample_moving = False
        self.gesture.missing(allow_recovery=0 <= age <= self.stale_after
                             and sample.status in ("lost", "coasting", "fallback"))
        if self.gesture.holding:
            self.tracking_state = "locked"
            self.motion.stop(now, self.click_anchor)
            return
        if self.click_anchor is not None:
            self.motion.stop(now, self.click_anchor)
            self.click_anchor = None
            self.lock_anchor_kind = None
        if fresh_tip and sample.status == "fallback" and sample.source == "classic" and self.can_coast:
            self.last_valid_time = now
        recent = self.last_valid_time is not None and now - self.last_valid_time <= TRACKING_GRACE
        self.tracking_state = ("fallback" if sample.status == "fallback" else "coasting") if recent else "lost"
        if recent and fresh_tip and self.can_coast and sample.status in ("coasting", "fallback"):
            if sample.timestamp != self.last_sample:
                point = self.map_point(sample.pointer_tip)
                if point is None or not all(math.isfinite(v) for v in point):
                    self._reject_mapping(now)
                    return
                self.motion.aim(point, sample.timestamp, now)
        else:
            self.motion.stop(now)
        if not recent:
            self.can_coast = False
        if (0 <= age <= self.stale_after
                and (self.last_sample is None or sample.timestamp > self.last_sample)):
            self.last_sample = sample.timestamp

    def _reject_mapping(self, now):
        self.history.clear()
        self.gesture.missing()
        self.motion.stop(now)
        self.sample_moving = self.can_coast = False
        self.rejection_reason = self.tracking_state = "mapping_rejected"

    def _render(self, now):
        position = self.click_anchor if self.gesture.holding else self.motion.render(now)
        if position is not None:
            output = tuple(round(v) for v in position)
            if (output != self.output_position or self.gesture.holding
                    or self.motion.direct and self.tracking_state == "tracking"):
                # OS/터치패드가 커서를 옮겨도 클릭 순간에만 원위치로 튀지 않게 유지한다.
                self.backend.move_to(*output)
                self.output_position = output
