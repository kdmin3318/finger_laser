"""검지 굽힘 좌클릭 / 검지를 편 채 중지 굽힘 우클릭. OS 입력과 분리한다."""


class FlexClickGesture:
    def __init__(self, arm_time=0.18, bend_time=0.12, cooldown=0.45, max_gap=0.25):
        self.arm_time, self.bend_time = arm_time, bend_time
        self.cooldown, self.max_gap = cooldown, max_gap
        self.last_click = float("-inf")
        self.reset()

    def reset(self):
        self.last_time = self.neutral = self.neutral_since = None
        self.armed = self.bent_since = None
        self.mode = self.reference = self.onset = self.release_since = None
        self.phase, self.frozen = "idle", False
        self.last_progress = self.last_progress_time = None

    @staticmethod
    def neutral_pose(states):
        if states[2:] != ("bent", "bent") or states[0] != "extended":
            return None
        return {"bent": "left", "extended": "right"}.get(states[1])

    def _closing(self, metrics, finger):
        if metrics is None or self.reference is None:
            return False
        current, reference = metrics[finger], self.reference[finger]
        return (current is not None and reference is not None
                and (reference[0] - current[0] >= 8 or reference[1] - current[1] >= 0.08))

    def _bend(self, states, timestamp, metrics=None):
        index, middle = states[:2]
        conflict = (self.mode == "right" and index == "bent"
                    or self.mode == "left" and middle == "extended")
        if conflict:
            self.phase = "cancelled"
        if self.phase in ("clicked", "cancelled"):
            return None
        finger = 0 if self.mode == "left" else 1
        current = metrics[finger] if metrics is not None else None
        if self.last_progress_time is None:
            self.last_progress_time = timestamp
        if current is not None:
            if (self.last_progress is None or self.last_progress[0] - current[0] > 0.5
                    or self.last_progress[1] - current[1] > 0.005):
                self.last_progress_time = timestamp
                self.last_progress = current
        certain = (index == "bent" and middle == "bent" if self.mode == "left"
                   else index == "extended" and middle == "bent")
        if not certain:
            self.bent_since = None
            if timestamp - self.last_progress_time > self.max_gap:
                self.phase = "cancelled"
            return None
        if self.bent_since is None:
            self.bent_since = timestamp
        if timestamp - self.bent_since < self.bend_time or timestamp - self.last_click < self.cooldown:
            return None
        self.last_click = timestamp
        self.phase = "clicked"
        return self.mode

    def update(self, states, timestamp, metrics=None, onset=None):
        if states is None or len(states) != 4:
            self.reset()
            return None
        if self.last_time is not None:
            if timestamp <= self.last_time:
                return None
            if timestamp - self.last_time > self.max_gap:
                self.reset()
        self.last_time = timestamp
        index, middle, ring, pinky = states
        if ring != "bent" or pinky != "bent":
            self.reset()
            return None
        neutral = self.neutral_pose(states)
        if self.frozen:
            # 같은 준비 자세로 돌아와 짧게 안정된 후에만 고정을 해제한다.
            finger = 0 if self.mode == "left" else 1
            current = metrics[finger] if metrics is not None else None
            reference = self.reference[finger] if self.reference is not None else None
            restored = (current is None or reference is None
                        or current[0] >= reference[0] - 2 and current[1] >= reference[1] - 0.02)
            progressing = (current is not None and self.last_progress is not None
                           and (self.last_progress[0] - current[0] > 0.1
                                or self.last_progress[1] - current[1] > 0.001))
            released = self.phase in ("clicked", "cancelled") or restored and not progressing
            if neutral == self.mode and released:
                if self.release_since is None:
                    self.release_since = timestamp
                if timestamp - self.release_since >= 0.09:
                    released = self.release_since
                    self.reset()
                    self.last_time = timestamp
                    self.neutral, self.neutral_since, self.reference = neutral, released, metrics
                return None
            self.release_since = None
            return self._bend(states, timestamp, metrics)
        if self.armed is not None:
            finger = 0 if self.armed == "left" else 1
            closing = onset is not None or states[finger] == "bent" or self._closing(metrics, finger)
            conflict = self.armed == "right" and index == "bent"
            if closing or conflict:
                self.mode = self.armed
                self.phase = "cancelled" if conflict else "bending"
                self.frozen, self.onset = True, onset.timestamp if onset is not None else timestamp
                return self._bend(states, timestamp, metrics)
        if neutral is not None:
            self.bent_since = None
            if neutral != self.neutral:
                self.neutral, self.neutral_since, self.armed = neutral, timestamp, None
                self.reference = metrics
            if timestamp - self.neutral_since >= self.arm_time:
                self.armed = self.mode = neutral
                self.phase = f"ready_{neutral}"
            return None
        # 불확실한 자세에서는 클릭 준비를 취소한다. 커서 이동 허용 여부는 별도로 판단한다.
        self.reset()
        return None
