"""좌표 변환: 대응점으로 호모그래피를 최소제곱(정규화 DLT, Hartley)으로 구한다."""
import numpy as np


def _normalize(pts):
    """평균을 원점으로, 평균 거리를 sqrt(2) 로 맞추는 변환. 수치 안정성을 높인다."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def find_homography(src, dst):
    """src(Nx2) -> dst(Nx2) 호모그래피 H(3x3). N >= 4. 점이 많으면 최소제곱 해가 된다.

    각 대응점이 A h = 0 의 두 식을 만들고, |A h| 를 최소화하는 h 는 A 의 가장 작은 특이값의 오른쪽 특이벡터다.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if len(src) < 4:
        raise ValueError("호모그래피에는 대응점이 4개 이상 필요합니다.")
    ts, td = _normalize(src), _normalize(dst)
    s = (ts @ np.c_[src, np.ones(len(src))].T).T
    d = (td @ np.c_[dst, np.ones(len(dst))].T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    return h / h[2, 2]


def apply_homography(h, pts):
    """점(Nx2 또는 (x, y))에 H 를 적용."""
    p = np.atleast_2d(np.asarray(pts, np.float64))
    q = (h @ np.c_[p, np.ones(len(p))].T).T
    out = q[:, :2] / q[:, 2:3]
    return out[0] if np.ndim(pts) == 1 else out


def reprojection_error(h, src, dst):
    """대응점별 변환 오차(px)."""
    return np.hypot(*(apply_homography(h, src) - np.asarray(dst, np.float64)).T)


def grid_targets(width, height, margin=0.1, n=3):
    """화면에 띄울 n x n 표적 좌표(행 우선). 가장자리에서 margin 비율만큼 안쪽."""
    xs = np.linspace(margin * width, (1 - margin) * width, n)
    ys = np.linspace(margin * height, (1 - margin) * height, n)
    return [(float(x), float(y)) for y in ys for x in xs]


class HoldCollector:
    """한 표적을 가리키는 동안 손끝이 '멈춰 있는' 구간을 찾아 대표 좌표(중앙값)를 낸다.

    최근 hold 초 동안의 표본이 max_spread(정규화 좌표 표준편차) 안에 모여 있으면 확정한다.
    손이 움직이면 오래된 표본부터 버려서 진행도가 다시 차오른다. 손이 안 보이면 처음부터.
    """

    # max_spread: 녹화 세션에서 손을 비교적 가만히 둔 0.9초 구간의 흔들림 중앙값이 ~0.013 이었다.
    # 0.006 은 너무 엄격해 링이 잘 안 찼다. 표적마다 중앙값을 쓰므로 0.012 로도 정확도 손해가 작다.
    def __init__(self, hold=0.8, max_spread=0.012, min_samples=10):
        self.hold, self.max_spread, self.min_samples = hold, max_spread, min_samples
        self.buf = []

    def reset(self):
        self.buf = []

    @property
    def progress(self):
        """0~1. 화면의 진행 링에 쓴다."""
        if len(self.buf) < 2:
            return 0.0
        return min((self.buf[-1][0] - self.buf[0][0]) / self.hold, 1.0)

    def add(self, pt, t):
        """새 표본을 넣는다. 확정되면 (x, y) 를, 아니면 None 을 돌려준다."""
        if pt is None:
            self.reset()
            return None
        if self.buf and t <= self.buf[-1][0]:
            return None  # 같은 카메라 샘플이 다시 들어온 경우
        self.buf.append((t, pt))
        # 멈춰 있지 않은 오래된 표본을 버린다
        while len(self.buf) > 2:
            pts = np.array([p for _, p in self.buf])
            if pts.std(axis=0).max() <= self.max_spread:
                break
            self.buf.pop(0)
        if len(self.buf) >= self.min_samples and self.buf[-1][0] - self.buf[0][0] >= self.hold:
            pts = np.array([p for _, p in self.buf])
            self.reset()
            return tuple(np.median(pts, axis=0).tolist())
        return None
