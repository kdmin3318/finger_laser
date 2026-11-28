"""꼬집기 판정. 카메라 프레임마다 손바닥, 윤곽 맨 끝(손끝), 손가락 수만 보고 정한다.

실제 손 녹화(2026-11-26)에 맞춘 순서:
 1. 검지를 세운 채 엄지를 옆으로 벌린다(손가락 2개, ㄴ 모양). 이 동안 점은 검지 끝을 따라다닌다.
 2. 검지를 엄지 쪽으로 접어 두 끝을 붙인다. 접기 시작하면 점을 고정하고, 붙으면 그 점에서 한 번 클릭(판서는 펜 내림).

붙인 손은 엄지와 검지가 한 덩어리가 되어 윤곽 맨 끝이 손바닥 쪽으로 내려온다. 그래서 두 끝을 따로 찾지 않고
'벌렸을 때의 손끝 거리 대비 지금 손끝 거리'로 닫힘을 본다. 엄지만 다시 접으면(검지는 서 있음) 손끝 거리가
그대로라 클릭이 아니다.
"""
from dataclasses import dataclass
from math import dist


def fingertip_pair(contour, defects, palm, fingers, image_shape):
    """손바닥보다 튀어나온 두 끝 사이에 실제 골이 있을 때만 (위쪽 검지 후보, 엄지 후보). 미리보기 표시용."""
    if fingers > 2:
        return None
    cx, cy, r = palm
    h, w = image_shape
    pairs = []
    for a, b, _, _ in defects:
        tips = sorted((tuple(contour[a]), tuple(contour[b])), key=lambda p: p[1])
        if all(1 < x < w - 2 and 1 < y < h - 2 and y < cy + 0.25 * r
               and dist((x, y), (cx, cy)) > 1.35 * r for x, y in tips):
            pairs.append(tuple(tips))
    return pairs[0] if len(pairs) == 1 else None  # 후보가 여럿이면 추측하지 않는다


@dataclass(frozen=True)
class PinchFrame:
    seq: int
    time: float                  # 검출 완료가 아니라 카메라 프레임을 받은 시각
    palm: tuple | None           # (cx, cy, r) 처리 해상도 좌표. 아래 좌표도 같은 프레임 기준
    pointing_tip: tuple | None   # 기존 '검지 하나' 판정일 때만
    pair: tuple | None           # 표시용. 판정에는 쓰지 않는다
    fingers: int = 0
    tip: tuple | None = None     # 손가락 수와 상관없는 윤곽 맨 끝
    open: bool = False           # 손을 편 상태(손가락을 붙이고 있어도)


class PinchGesture:
    MAX_AGE = 0.15
    # 손끝 거리 / 손바닥 반경. 실측: 편 검지 3.1~3.4, 꼬집은 손 2.3~2.7, 주먹 1.5~1.8
    EXTENDED = 2.85
    # 벌렸을 때 손끝 거리 대비 비율. 실측: 꼬집으면 0.66~0.73, 엄지만 접으면 1.0 근처
    CLOSE = 0.85
    HOLD = 0.95                  # 이 아래로 내려오면 접기 시작한 것으로 보고 점을 고정한다
    OPEN_FRAMES = 2              # 벌린 자세가 연속 이만큼 보여야 인정(한 프레임짜리 잡음 제외)
    CLOSED_FRAMES = 2
    RETRACT_FRAMES = 3           # 엄지만 접은 자세(다시 가리키기)가 이만큼 이어지면 처음으로
    MAX_CLOSING = 0.6            # 접기 시작한 뒤 이 시간(s) 안에 붙어야 한다
    AIM_FRAMES = 3

    def __init__(self):
        self.last_seq = self.last_time = None
        self.open_reach = None   # 마지막으로 벌렸을 때의 손끝 거리(px). 판서가 펜을 뗄 때 기준으로 쓴다
        self.cancel()

    def cancel(self):
        self.phase = "aim"       # aim -> opening -> armed -> closing -> (클릭) aim
        self.anchor = None       # 접기 시작한 순간 고정한 점. 클릭 좌표가 된다
        self.aim_count, self.aim_ready = 0, False
        self.previous_palm = self.last_dot = None
        self.open_frames = self.closed_frames = self.retract = 0
        self.closing_since = None

    @property
    def tracking(self):
        """엄지를 벌린 채 조준하는 중. 손가락이 2개여도 점이 검지 끝을 따라가야 한다."""
        return self.phase in ("opening", "armed")

    def update(self, frame, now, dot, enabled=True):
        """dot: 새 검출 결과를 적용하기 **전** 실제로 표시한 점. 클릭 순간에만 고정해 둔 위치를 반환."""
        if not enabled or frame is None or not 0 <= now - frame.time < self.MAX_AGE:
            self.cancel()
            return None
        if frame.seq == self.last_seq:  # 렌더 타이머로 같은 카메라 샘플을 두 번 세지 않는다
            return None
        if self.last_seq is not None and (frame.seq != self.last_seq + 1
                                          or not 0 < frame.time - self.last_time < self.MAX_AGE):
            self.cancel()               # 건너뛴 프레임이 손 유실이었을 수도 있다
        self.last_seq, self.last_time = frame.seq, frame.time
        if frame.palm is None or frame.tip is None or frame.open or frame.fingers > 2:
            self.cancel()
            return None
        cx, cy, r = frame.palm
        if self.previous_palm is not None:
            px, py, pr = self.previous_palm
            if dist((cx, cy), (px, py)) > 0.7 * pr or not 0.7 < r / pr < 1.4:
                self.cancel()           # 다른 덩어리로 튄 것
        self.previous_palm = frame.palm
        reach = dist(frame.tip, (cx, cy))

        if self.phase == "aim":
            extended = reach >= self.EXTENDED * r
            self.aim_count = self.aim_count + 1 if frame.fingers == 1 and extended else 0
            self.aim_ready = self.aim_count >= self.AIM_FRAMES
            if frame.fingers == 2 and extended:
                self.phase, self.open_frames, self.open_reach = "opening", 1, reach
                self.last_dot = dot
            return None

        ratio = reach / self.open_reach
        if frame.fingers == 2 and ratio >= self.HOLD:       # 벌린 채 조준 중
            if self.phase == "closing":
                self.anchor = self.closing_since = None     # 접다가 다시 벌림: 점을 풀어 준다
                self.phase = "armed"
            self.open_frames += 1
            if self.open_frames >= self.OPEN_FRAMES:
                self.phase = "armed"
            self.open_reach += 0.2 * (reach - self.open_reach)   # 손이 가까워지거나 멀어지는 것을 따라간다
            self.last_dot = dot if dot is not None else self.last_dot
            self.retract = self.closed_frames = 0
            return None
        if self.phase == "opening":                         # 벌림이 한 프레임뿐이었다
            self.cancel()
            return None
        if frame.fingers == 1 and ratio >= self.HOLD:       # 엄지만 접었다: 다시 가리키는 자세
            self.retract += 1
            if self.retract >= self.RETRACT_FRAMES:
                self.cancel()
            return None
        if self.phase == "armed":
            if dot is None and self.last_dot is None:       # 고정할 점이 화면에 없었다
                self.cancel()
                return None
            # 지금 화면에 보이는 점에서 고정한다(이 프레임부터 앱이 점을 움직이지 않는다)
            anchor = dot if dot is not None else self.last_dot
            self.phase, self.anchor, self.closing_since = "closing", anchor, frame.time
        if frame.time - self.closing_since > self.MAX_CLOSING:
            self.cancel()
            return None
        self.closed_frames = self.closed_frames + 1 if frame.fingers <= 1 and ratio <= self.CLOSE else 0
        if self.closed_frames >= self.CLOSED_FRAMES:
            click = self.anchor
            self.cancel()               # 다음 클릭에도 새로 벌려야 한다
            return click
        return None
