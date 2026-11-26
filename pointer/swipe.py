"""손바닥을 편 채 좌우로 휘두르는 스와이프 판정. 카메라 프레임마다 손바닥 중심 궤적만 본다.

레이저(검지 하나)나 꼬집기(손가락 0~2개)와 겹치지 않도록 **손가락 3개 이상 편 손**의 움직임만 센다.
거울 모드 영상 기준이라 사용자가 보는 방향과 같다: 오른쪽 -> 왼쪽으로 쓸면 "next", 반대는 "prev".
"""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class SwipeFrame:
    seq: int
    time: float               # 카메라 프레임을 받은 시각
    palm: tuple | None        # (cx, cy, r) 처리 해상도 좌표
    fingers: int
    width: int                # 처리 해상도의 탐색 영역 폭(px). 거리를 이 폭의 비율로 잰다
    open: bool | None = None  # 손을 편 상태(검출기의 open_hand). None 이면 손가락 수로 판단


class SwipeGesture:
    WINDOW = 0.5          # 이 시간(s) 안에 아래 거리만큼 움직여야 스와이프
    MIN_DIST = 0.25       # 탐색 영역 폭 대비 최소 가로 이동
    MIN_DIST_PALM = 2.5   # 손바닥 반경 대비 최소 가로 이동(손이 작게 찍힐 때)
    MAX_SLOPE = 0.6       # 세로 이동 / 가로 이동 상한. 넘으면 손을 올리거나 내린 것
    MIN_STRAIGHT = 0.8    # 순 이동 / 누적 이동. 좌우로 흔든 것은 제외
    OPEN_FINGERS = 3
    MAX_GAP = 3           # 연속으로 손을 놓쳐도 되는 프레임 수(빠른 움직임의 번짐)
    MAX_STEP = 0.2        # 한 프레임 사이 이 비율보다 멀리 튀면 다른 덩어리로 보고 처음부터
    COOLDOWN = 0.7        # 스와이프 직후 모든 스와이프 무시(s)
    RETURN_BLOCK = 1.2    # 손을 제자리로 되돌리는 반대 방향 움직임 무시(s)

    def __init__(self):
        self.history = deque()
        self.last_seq = None
        self.missed = 0
        self.cooldown_until = 0.0
        self.block_dir, self.block_until = None, 0.0

    def reset(self):
        self.history.clear()
        self.missed = 0

    def update(self, frame):
        """새 카메라 프레임마다 한 번. 스와이프가 끝난 프레임에서만 "next" 또는 "prev"."""
        if frame.seq == self.last_seq:
            return None
        if self.last_seq is not None and frame.seq != self.last_seq + 1:
            self.reset()
        self.last_seq = frame.seq
        if frame.palm is None or frame.width <= 0:
            self.missed += 1
            if self.missed > self.MAX_GAP:
                self.reset()
            return None
        self.missed = 0
        cx, cy, r = frame.palm
        w = float(frame.width)
        x, y = cx / w, cy / w
        if self.history:
            _, px, py, _, _ = self.history[-1]
            if abs(x - px) > self.MAX_STEP or abs(y - py) > self.MAX_STEP:
                self.reset()
        opened = frame.fingers >= self.OPEN_FINGERS if frame.open is None else frame.open
        self.history.append((frame.time, x, y, r / w, opened))
        while self.history and frame.time - self.history[0][0] > self.WINDOW:
            self.history.popleft()
        if frame.time < self.cooldown_until:
            return None
        return self._check(frame.time)

    def _check(self, now):
        h = list(self.history)
        if len(h) < 4:
            return None
        # 현재 프레임으로 끝나는 구간 중 조건을 만족하는 가장 긴 구간을 찾는다
        xs = [s[1] for s in h]
        for i in range(len(h) - 3):
            seg = h[i:]
            dx = xs[-1] - xs[i]
            dy = seg[-1][2] - seg[0][2]
            path = sum(abs(b - a) for a, b in zip(xs[i:], xs[i + 1:]))
            palm_r = sorted(s[3] for s in seg)[len(seg) // 2]
            need = max(self.MIN_DIST, self.MIN_DIST_PALM * palm_r)
            open_ratio = sum(s[4] for s in seg) / len(seg)
            if (abs(dx) >= need and abs(dy) <= self.MAX_SLOPE * abs(dx)
                    and abs(dx) >= self.MIN_STRAIGHT * path and open_ratio >= 0.5 and seg[0][4]):
                direction = "next" if dx < 0 else "prev"
                if direction == self.block_dir and now < self.block_until:
                    return None
                self.reset()
                self.cooldown_until = now + self.COOLDOWN
                self.block_dir = "prev" if direction == "next" else "next"
                self.block_until = now + self.RETURN_BLOCK
                return direction
        return None
