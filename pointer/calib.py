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
