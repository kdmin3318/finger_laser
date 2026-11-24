"""검지 / 검지·중지 굽힘의 준비-유지-해제 상태 기계. OS 입력과 분리한다."""


class FlexClickGesture:
    def __init__(self, arm_time=0.18, bend_time=0.12, cooldown=0.45, max_gap=0.25):
        self.arm_time, self.bend_time = arm_time, bend_time
        self.cooldown, self.max_gap = cooldown, max_gap
        self.last_click = float("-inf")
        self.reset()

    def reset(self):
        self.last_time = self.neutral = self.neutral_since = None
        self.armed = self.bent_since = None

    def update(self, states, timestamp):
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
        neutral = None
        if index == "extended":
            if middle == "bent":
                neutral = "left"
            elif middle == "extended":
                neutral = "right"
        if neutral is not None:
            self.bent_since = None
            if neutral != self.neutral:
                self.neutral, self.neutral_since = neutral, timestamp
                # 우클릭 준비 후 중지가 먼저 접히는 짧은 중간 자세도 허용한다.
                if not (self.armed == "right" and neutral == "left"):
                    self.armed = None
            if timestamp - self.neutral_since >= self.arm_time:
                self.armed = neutral
            return None
        self.neutral = self.neutral_since = None
        if self.armed is None:
            return None
        if index != "bent" or middle != "bent":
            self.bent_since = None
            return None
        if self.bent_since is None:
            self.bent_since = timestamp
        if timestamp - self.bent_since < self.bend_time:
            return None
        if timestamp - self.last_click < self.cooldown:
            return None
        button = self.armed
        self.last_click = timestamp
        self.armed = self.bent_since = None  # 다시 펴서 준비하기 전에는 반복하지 않는다.
        return button
