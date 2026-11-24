"""신선한 추적 결과만 사용해 포인터 이동과 클릭을 연결한다. 백엔드는 주입 가능하다."""
import math
import time

from hybrid.gestures import FlexClickGesture
from hybrid.motion import CursorMotion
from hybrid.tracking import TrackingSample
from hybrid.coordinates import normalized_point
from hybrid.history import BendHistory, BendOnset


class MouseController:
    def __init__(self, backend, map_point, clock=None, stale_after=0.15):
        self.backend, self.map_point = backend, map_point
        self.clock = clock or time.perf_counter
        self.stale_after = stale_after
        self.gesture = FlexClickGesture()
        self.motion = CursorMotion()
        self.history = BendHistory()
        self.click_counts = {"left": 0, "right": 0}
        self.last_click_position = None
        self.enabled = True
        self.error = None
        self.reset()

    def reset(self):
        self.gesture.reset()
        self.motion.reset()
        self.last_sample = self.output_position = self.stable_position = None
        self.last_valid_time = self.uncertain_since = None
        self.await_neutral = False
        self.release_mode = None
        self.sample_stable = False
        self.tracking_state = "idle"
        self.rejection_reason = None
        self.history.clear()
        self.click_anchor = self.click_onset = None

    @property
    def position(self):
        return self.motion.position

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.error = None
        self.reset()

    def update(self, sample, allowed=True):
        if not self.enabled or not allowed:
            self.reset()
            return
        if not isinstance(sample, TrackingSample):
            sample = TrackingSample(*sample)
        now = self.clock()
        try:
            age = now - sample.timestamp
            valid_tip = normalized_point(sample.tip)
            if (not 0 <= age <= self.stale_after or not valid_tip
                    or sample.states is None or sample.status != "tracked"):
                self._missing(sample, now, valid_tip and 0 <= age <= self.stale_after)
                self._render(now)
                return
            if sample.timestamp == self.last_sample:
                self._render(now)  # 새 영상이 없어도 UI 주기로 보간한다.
                if self.sample_stable:
                    self.stable_position = self.position
                    self.history.update_displayed(sample.timestamp, self.output_position)
                return
            if self.last_sample is not None and sample.timestamp < self.last_sample:
                self.gesture.reset()
                self.motion.stop(now)
            self.last_sample, self.last_valid_time = sample.timestamp, now
            self.sample_stable = False
            point = self.map_point(sample.tip)
            if len(sample.states) != 4:
                self._missing(sample, now, False)
                return
            neutral = self.gesture.neutral_pose(sample.states)
            if self.await_neutral:
                if neutral is None or self.release_mode is not None and neutral != self.release_mode:
                    self.gesture.reset()
                    self.motion.stop(now)
                    self.tracking_state = "uncertain"
                    self._render(now)
                    return
                self.await_neutral, self.release_mode = False, None
            was_frozen = self.gesture.frozen
            mode = self.gesture.armed or neutral
            baseline = self.history.baseline(sample.timestamp, mode) if mode is not None else None
            onset = (self.history.onset(sample, self.gesture.armed)
                     if self.gesture.armed is not None and not was_frozen else None)
            if baseline is not None and baseline.sample.metrics is not None and not was_frozen:
                self.gesture.reference = baseline.sample.metrics
            # 이동보다 먼저 굽힘을 판정한다. 아직 extended인 초기 굽힘도 계측값으로 감지한다.
            button = self.gesture.update(sample.states, sample.timestamp, sample.metrics, onset=onset)
            if self.gesture.frozen:
                if not was_frozen:
                    self.click_onset = onset or BendOnset(
                        baseline.sample.timestamp if baseline is not None else sample.timestamp,
                        baseline.screen if baseline is not None else self.stable_position or self.position,
                        self.gesture.mode, None, None, "categorical_bend")
                    self.click_anchor = self.click_onset.position
                    self.motion.stop(now, self.click_anchor)
                    self.release_mode = self.gesture.mode
                self.tracking_state = "frozen"
            else:
                neutral = self.gesture.neutral_pose(sample.states)
                if was_frozen:
                    self.history.clear()
                    if neutral is None or neutral != self.release_mode:
                        self.await_neutral = True
                    else:
                        self.release_mode = None
                uncertain = "transition" in sample.states
                if uncertain:
                    if self.uncertain_since is None:
                        self.uncertain_since = now
                else:
                    self.uncertain_since = None
                # 손가락 자세와 위치 관측의 신뢰도를 구분한다. 다른 손가락/각도의 불확실성으로
                # 유효한 검지 위치 추적을 중단하지 않는다.
                can_move = sample.states[0] in ("extended", "transition")
                if self.await_neutral:
                    can_move = False
                if can_move:
                    if point is None or not all(math.isfinite(v) for v in point):
                        self._reject_mapping(now)
                        return
                    self.rejection_reason = None
                    self.await_neutral = False
                    self.motion.aim(point, sample.timestamp, now)
                    self.tracking_state = "tracking"
                else:
                    self.motion.stop(now)
                    self.tracking_state = "uncertain"
            self._render(now)
            self.history.append(sample, self.output_position, neutral if not self.gesture.frozen else None)
            if not self.gesture.frozen and self.gesture.neutral_pose(sample.states) is not None:
                # 초기 굽힘 때의 좌표를 덮어쓰지 않도록 기준 자세에 가까운 관측만 저장한다.
                finger = 0 if self.gesture.neutral_pose(sample.states) == "left" else 1
                reference = self.gesture.reference
                measurement = sample.metrics[finger] if sample.metrics is not None else None
                if (measurement is None or reference is None or reference[finger] is None
                        or (reference[finger][0] - measurement[0] < 4
                            and reference[finger][1] - measurement[1] < 0.04)):
                    self.stable_position = self.position
                    self.sample_stable = True
            if button is not None and self.output_position is not None:
                self.backend.move_to(*self.output_position)
                self.backend.click(button)
                self.click_counts[button] += 1
                self.last_click_position = self.output_position
        except (OSError, RuntimeError, ValueError) as e:
            self.enabled = False
            self.error = str(e)
            self.reset()

    def _missing(self, sample, now, valid_tip):
        self.history.clear()
        self.sample_stable = False
        was_frozen = self.gesture.frozen
        self.gesture.reset()  # 짧은 검출 실패도 대기 중 클릭은 취소한다.
        if was_frozen:
            self.await_neutral = True
        if valid_tip and sample.status == "fallback" and sample.source == "classic":
            self.last_valid_time = now
        recent = self.last_valid_time is not None and now - self.last_valid_time <= 0.25
        self.tracking_state = ("fallback" if sample.status == "fallback" else "coasting") if recent else "lost"
        if recent and valid_tip and sample.status in ("coasting", "fallback") and not self.await_neutral:
            if sample.timestamp != self.last_sample:
                point = self.map_point(sample.tip)
                if point is None or not all(math.isfinite(v) for v in point):
                    self._reject_mapping(now)
                    return
                else:
                    self.motion.aim(point, sample.timestamp, now)
        else:
            self.motion.stop(now)
        self.last_sample = sample.timestamp
        if not recent:
            self.await_neutral = True
            self.release_mode = None

    def _reject_mapping(self, now):
        self.history.clear()
        self.gesture.reset()
        self.motion.stop(now)
        self.sample_stable = False
        self.stable_position = None
        self.await_neutral, self.release_mode = False, None
        self.rejection_reason = "mapping_rejected"
        self.tracking_state = "mapping_rejected"

    def _render(self, now):
        position = self.motion.render(now)
        if position is not None:
            output = tuple(round(v) for v in position)
            if output != self.output_position:
                self.backend.move_to(*output)
                self.output_position = output
