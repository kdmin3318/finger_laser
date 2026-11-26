"""두 손끝의 윤곽과 연속된 카메라 관측으로 판정한다. 좌표 입력/출력은 모의 실행도 가능하다."""
from dataclasses import dataclass
from math import dist

THUMB_OUT = 2.0   # 엄지 후보는 손바닥 중심에서 이만큼(x 반경) 나와야 한다. 접힌 새끼 쪽 마디는 ~1.4


def fingertip_pair(contour, defects, palm, fingers, image_shape):
    """손바닥보다 튀어나온 두 끝 사이에 실제 골이 있을 때만 (위쪽 검지 후보, 엄지 후보)."""
    if fingers > 2:
        return None
    cx, cy, r = palm
    h, w = image_shape
    pairs = []
    for a, b, _, _ in defects:
        tips = sorted((tuple(contour[a]), tuple(contour[b])), key=lambda p: p[1])
        if (all(1 < x < w - 2 and 1 < y < h - 2 and y < cy + 0.25 * r
                and dist((x, y), (cx, cy)) > 1.35 * r for x, y in tips)
                and dist(tips[1], (cx, cy)) > THUMB_OUT * r):
            pairs.append(tuple(tips))
    return pairs[0] if len(pairs) == 1 else None  # 후보가 여럿이면 추측하지 않는다


@dataclass(frozen=True)
class PinchFrame:
    seq: int
    time: float                  # 검출 완료가 아니라 카메라 프레임을 받은 시각
    palm: tuple | None           # 아래 세 필드는 같은 프레임의 처리 해상도 좌표
    pointing_tip: tuple | None   # 기존 '검지 하나' 판정일 때만
    pair: tuple | None
    fingers: int = 0             # 아래 둘은 판서(주먹 지우기)용
    tip: tuple | None = None     # 손가락 수와 상관없는 윤곽 맨 끝


class PinchGesture:
    MAX_AGE = 0.15
    AIM_TIME = 0.15
    AIM_RADIUS = 12.0            # 화면 논리 px. 평활이 끝난 점을 기준으로 한다
    OPEN = 1.65                  # 두 끝 사이 거리 / 손바닥 반경
    CLOSE = 0.85
    MAX_GESTURE = 1.5

    def __init__(self):
        self.last_seq = self.last_time = None
        self.cancel()

    def cancel(self):
        self.phase = "aim"
        self.anchor = None
        self.aim_origin = self.aim_since = self.pointing_tip = None
        self.aim_count, self.aim_ready = 0, False
        self.previous_palm = self.previous_pair = None
        self.closed_frames = 0

    def update(self, frame, now, dot, enabled=True):
        """dot: 새 검출 결과를 적용하기 **전** 실제로 표시한 점. 클릭 순간에만 그 위치를 반환."""
        if not enabled or frame is None or not 0 <= now - frame.time < self.MAX_AGE:
            self.cancel()
            return None
        if frame.seq == self.last_seq:  # 렌더 타이머로 같은 카메라 샘플을 두 번 세지 않는다
            return None
        if self.last_seq is not None and (frame.seq != self.last_seq + 1
                                          or not 0 < frame.time - self.last_time < self.MAX_AGE):
            self.cancel()               # 건너뛴 프레임이 손 유실이었을 수도 있다
        self.last_seq, self.last_time = frame.seq, frame.time
        if frame.palm is None:
            self.cancel()
            return None
        cx, cy, r = frame.palm
        if self.previous_palm is not None:
            px, py, pr = self.previous_palm
            if dist((cx, cy), (px, py)) > 0.7 * pr or not 0.7 < r / pr < 1.4:
                self.cancel()
        self.previous_palm = frame.palm

        if frame.pair is None:
            if self.phase == "closing" and frame.pointing_tip is not None:
                click = self.anchor     # 다가오던 엄지가 검지에 붙어 윤곽에서 사라졌다
                self.cancel()
                return click
            if self.phase != "aim" or frame.pointing_tip is None or dot is None:
                self.cancel()
                return None
            # 프레임마다 점이 조금씩만 움직이면 조준 중으로 본다. 거리 고정 기준은 평활 필터가
            # 천천히 따라오는 것만으로도 끊겨, 손을 멈춰도 조준이 완료되지 않았다.
            if self.aim_origin is None or dist(dot, self.aim_origin) > self.AIM_RADIUS / 2:
                self.aim_since, self.aim_count = frame.time, 0
            self.aim_origin = dot
            self.aim_count += 1
            self.aim_ready = self.aim_count >= 3 and frame.time - self.aim_since >= self.AIM_TIME
            self.pointing_tip = frame.pointing_tip
            return None

        index, thumb = frame.pair
        gap = dist(index, thumb) / r
        # 펼칠 때는 위로 세운 검지 옆에, 더 낮고 짧은 엄지가 보여야 한다.
        open_pose = (gap >= self.OPEN and abs(index[0] - cx) < 1.6 * r and index[1] < cy - 1.6 * r
                     and abs(thumb[0] - cx) > 0.85 * r and thumb[1] > cy - 1.5 * r
                     and dist(index, (cx, cy)) > dist(thumb, (cx, cy)) + 0.2 * r)
        if self.phase == "aim":
            if not self.aim_ready or dist(index, self.pointing_tip) >= 0.85 * r:   # 화면 점은 엄지를 벌리며 흔들려 보지 않는다
                self.cancel()
            elif open_pose:
                self.anchor, self.started = dot or self.aim_origin, frame.time
                self.phase = "opening"
            else:
                return None         # 엄지가 벌어지는 중: 조준은 유지
        elif (frame.time - self.started > self.MAX_GESTURE or
              any(dist(a, b) > 0.85 * r for a, b in zip(self.previous_pair, frame.pair))):
            self.cancel()
        elif self.phase == "opening":
            if open_pose:               # 연속 두 프레임 이상 벌린 자세
                self.phase = "armed"
            else:
                self.cancel()
        elif self.phase == "armed":
            if self.CLOSE < gap < self.OPEN:
                self.phase, self.min_gap = "closing", gap
            elif gap <= self.CLOSE:     # 접근하는 구간을 관측하지 못함
                self.cancel()
        elif self.phase == "closing":
            if gap > self.min_gap + 0.3:
                self.cancel()
            else:
                self.min_gap = min(gap, self.min_gap)
                self.closed_frames = self.closed_frames + 1 if gap <= self.CLOSE else 0
                if self.closed_frames >= 2:
                    click = self.anchor
                    self.cancel()       # 다음 클릭에도 새 조준과 벌림이 필요하다
                    return click
        self.previous_pair = frame.pair if self.anchor is not None else None
        return None
