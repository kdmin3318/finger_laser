"""형태 분석: 윤곽 추적, 볼록 껍질, 볼록 결함, 손바닥 중심, 손가락 수, 손끝 (numpy 직접 구현)."""
import numpy as np

# 8방향 이웃 (dy, dx), 시계 방향(영상 좌표, y 는 아래로): W, NW, N, NE, E, SE, S, SW
DIRS = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
DIR_INDEX = {d: i for i, d in enumerate(DIRS)}


def trace_contour(mask):
    """Moore 이웃 추적으로 바깥 윤곽을 시계 방향으로 따라간다.

    시작점은 래스터 순서로 처음 만나는 전경 픽셀(가장 위, 그중 가장 왼쪽)이고,
    Jacob 의 정지 조건(시작점에서 두 번째 점으로 다시 가려 할 때 멈춤)을 쓴다.
    반환: Nx2 int 배열 (x, y). 전경이 없으면 빈 배열.
    """
    h, w = mask.shape
    pw = w + 2
    padded = np.zeros((h + 2, pw), np.uint8)
    padded[1:-1, 1:-1] = mask
    flat = padded.ravel().tobytes()  # 바이트 인덱싱이 numpy 스칼라 인덱싱보다 훨씬 빠르다
    first = flat.find(1)
    if first < 0:
        return np.zeros((0, 2), np.int32)
    offsets = [dy * pw + dx for dy, dx in DIRS]
    # back[d][k]: 방향 d 로 이동한 뒤, 직전에 검사한 이웃(d-1)이 새 위치에서 어느 방향인지
    back_after = []
    for d in range(8):
        pdy, pdx = DIRS[(d - 1) % 8]
        ndy, ndx = DIRS[d]
        back_after.append(DIR_INDEX[(pdy - ndy, pdx - ndx)])

    start = first
    contour = [start]
    cur, back = start, 0          # 시작점의 서쪽은 배경(래스터 순서상)
    second = None
    for _ in range(4 * h * w + 8):
        for k in range(1, 9):
            d = (back + k) % 8
            nxt = cur + offsets[d]
            if flat[nxt]:
                break
        else:
            break  # 고립된 한 점
        if second is None:
            second = nxt
        elif cur == start and nxt == second:
            break
        back = back_after[d]
        cur = nxt
        contour.append(cur)
    if len(contour) > 1 and contour[-1] == start:
        contour.pop()
    idx = np.array(contour, np.int64)
    ys, xs = idx // pw - 1, idx % pw - 1
    return np.stack([xs, ys], axis=1).astype(np.int32)


def convex_hull(points):
    """Andrew monotone chain. 반환: 껍질 꼭짓점의 인덱스(points 기준)."""
    n = len(points)
    if n < 3:
        return np.arange(n)
    order = np.lexsort((points[:, 1], points[:, 0])).tolist()
    pts = points.tolist()

    def cross(o, a, b):
        return ((pts[a][0] - pts[o][0]) * (pts[b][1] - pts[o][1])
                - (pts[a][1] - pts[o][1]) * (pts[b][0] - pts[o][0]))

    lower, upper = [], []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return np.array(lower[:-1] + upper[:-1], np.int64)


def convexity_defects(contour, hull_idx, min_depth=0.0):
    """볼록 결함: 껍질의 이웃한 두 꼭짓점 사이에서 윤곽이 가장 깊이 파인 점.

    반환: [(start_idx, end_idx, far_idx, depth), ...] (깊이 큰 순)
    """
    h = np.unique(hull_idx)  # 윤곽 순서로 정렬
    n = len(contour)
    out = []
    if len(h) < 3:
        return out
    pts = contour.astype(np.float64)
    for a, b in zip(h, np.roll(h, -1)):
        seg = np.arange(a + 1, b) if b > a else np.r_[np.arange(a + 1, n), np.arange(0, b)]
        if len(seg) == 0:
            continue
        pa, pb = pts[a], pts[b]
        ab = pb - pa
        norm = np.hypot(*ab)
        if norm < 1e-9:
            continue
        rel = pts[seg] - pa
        dist = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / norm
        j = int(np.argmax(dist))
        if dist[j] >= min_depth:
            out.append((int(a), int(b), int(seg[j]), float(dist[j])))
    out.sort(key=lambda t: -t[3])
    return out


def palm_center(mask):
    """손바닥 중심과 반경: 침식을 반복해 마지막까지 살아남는 영역 = 가장 두꺼운 곳(손바닥).

    한 번에 1픽셀씩 침식하되 3x3 정사각형과 십자(+) 구조 요소를 번갈아 쓴다(팔각형 거리).
    정사각형만 쓰면 타원(손바닥)과 직사각형(팔) 두께 차이가 거의 안 나서 중심이 팔로 밀린다.
    침식 횟수 ~= 유클리드 내접원 반경, 마지막 생존 영역의 무게중심 = 손바닥 중심.
    반환: (cx, cy, r) 또는 None
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cur = np.zeros((y1 - y0 + 2, x1 - x0 + 2), bool)  # 바깥은 배경이어야 가장자리에서 침식된다
    cur[1:-1, 1:-1] = mask[y0:y1, x0:x1]
    steps = 0
    while True:
        nxt = _erode_step(cur, square=(steps % 2 == 1))
        if not nxt.any():
            break
        cur, steps = nxt, steps + 1
    by, bx = np.nonzero(cur)
    # 팔각형 거리는 유클리드 거리보다 약간 크게 나오므로 보정(평균 ~1.08배)
    return float(bx.mean() + x0 - 1), float(by.mean() + y0 - 1), (steps + 0.5) / 1.08


def _erode_step(m, square):
    """1픽셀 침식(영상 밖은 배경). square=False 면 십자(4-이웃), True 면 3x3(8-이웃)."""
    out = m.copy()
    out[1:, :] &= m[:-1, :]
    out[:-1, :] &= m[1:, :]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    out[0, :] = out[-1, :] = False
    out[:, 0] = out[:, -1] = False
    if square:
        out[1:, 1:] &= m[:-1, :-1]
        out[1:, :-1] &= m[:-1, 1:]
        out[:-1, 1:] &= m[1:, :-1]
        out[:-1, :-1] &= m[1:, 1:]
    return out


def count_fingers(mask, cx, cy, radius, palm_r=None, min_width=0.4, n_samples=360):
    """손바닥 중심 둘레의 원을 따라가며 손 영역을 몇 번 가로지르는지 센다.

    원과 겹치는 연속 구간 하나가 손가락 하나(또는 손목)다. 아래쪽을 향하고 굵은 구간은 손목으로 본다.
    손바닥 반경(palm_r)의 min_width 배보다 얇은 구간은 접힌 손가락 마디의 혹이나 잡음으로 보고 뺀다.
    반환: (손가락 수, 구간 목록[(중심 각도, 호 길이 px)])
    """
    h, w = mask.shape
    t = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    xs = np.rint(cx + radius * np.cos(t)).astype(int)
    ys = np.rint(cy + radius * np.sin(t)).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    on = np.zeros(n_samples, bool)
    on[inside] = mask[ys[inside], xs[inside]]
    if on.all() or not on.any():
        return 0, []
    shift = int(np.argmin(on))           # 배경에서 시작하도록 회전(구간이 끝에서 안 잘리게)
    on = np.roll(on, -shift)
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    arc = 2 * np.pi * radius / n_samples
    segs, fingers = [], 0
    for s, e in zip(starts, ends):
        ang = t[(shift + (s + e - 1) // 2) % n_samples]
        width = (e - s) * arc
        segs.append((float(ang), float(width)))
        downward = np.sin(ang) > 0.5      # 영상 좌표에서 아래(손목, 팔 쪽)
        if downward and width > 0.6 * radius:
            continue
        if width > 0.9 * radius:          # 손가락이라기엔 너무 굵다(뭉친 손가락 등)
            continue
        if palm_r and width < min_width * palm_r:  # 마디 혹, 잡음
            continue
        fingers += 1
    return fingers, segs


def find_tip(contour, cx, cy, segs=None, radius=None):
    """손끝 = 손가락 방향으로 가장 멀리 나간 윤곽점.

    손가락 구간(segs)이 있으면 가장 위쪽을 향한 손가락의 방향을 축으로 삼고,
    그 방향 +-30도 안의 점들 중 축 위로의 투영이 가장 큰 점을 고른다.
    '중심에서 가장 먼 점' 보다 손바닥 중심 추정 오차에 덜 민감하다.
    손가락 구간이 없으면 정해둔 자세(검지 위로)에 맞춰 위쪽(-y)을 축으로 쓴다.
    가장 먼 점 근처 몇 점을 평균해 픽셀 단위 흔들림을 줄인다.
    """
    pts = contour.astype(np.float64)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    a0 = -np.pi / 2
    cand = np.ones(len(pts), bool)
    if segs and radius:
        finger_dirs = [a for a, wdt in segs if not (np.sin(a) > 0.5 and wdt > 0.6 * radius)
                       and wdt <= 0.9 * radius]
        if finger_dirs:
            a0 = min(finger_dirs, key=np.sin)
            diff = np.angle(np.exp(1j * (np.arctan2(dy, dx) - a0)))
            sel = (np.abs(diff) < np.radians(30)) & (np.hypot(dx, dy) > radius)
            if sel.any():
                cand = sel
    proj = dx * np.cos(a0) + dy * np.sin(a0)
    d = np.where(cand, proj, -np.inf)
    m = d.max()
    near = d >= m - 1.5
    return float(pts[near, 0].mean()), float(pts[near, 1].mean())
