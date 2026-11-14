"""손 영역 분할: 피부색 히스토그램 역투영 + 배경 차분 (numpy 직접 구현)."""
import numpy as np

from .morph import box_mean

BINS = 32            # Cr, Cb 축을 각각 32칸으로 양자화
SHIFT = 3            # 256 / 32 = 8 -> 하위 3비트를 버리면 칸 번호
FALLBACK_CR = (133, 173)   # 샘플링 전 기본 피부 범위(Chai & Ngan, 1999)
FALLBACK_CB = (77, 127)


def _hist2d(cr, cb):
    idx = (cr.ravel() >> SHIFT).astype(np.int64) * BINS + (cb.ravel() >> SHIFT)
    return np.bincount(idx, minlength=BINS * BINS).reshape(BINS, BINS).astype(np.float64)


def _blur_hist(h, r):
    """히스토그램을 살짝 번지게 해서, 샘플에 딱 없던 비슷한 색도 피부로 인정한다."""
    if r <= 0:
        return h
    return box_mean(h, r)


class SkinModel:
    """Cr-Cb 2D 히스토그램 기반 피부 확률 모델."""

    def __init__(self, hist):
        self.hist = hist.astype(np.float32)

    @classmethod
    def fallback(cls):
        """샘플링 전에 쓰는 고정 범위 모델."""
        h = np.zeros((BINS, BINS), np.float32)
        h[FALLBACK_CR[0] >> SHIFT:(FALLBACK_CR[1] >> SHIFT) + 1,
          FALLBACK_CB[0] >> SHIFT:(FALLBACK_CB[1] >> SHIFT) + 1] = 1.0
        return cls(h)

    @classmethod
    def from_samples(cls, cr_skin, cb_skin, cr_all=None, cb_all=None, blur=1):
        """손바닥 샘플로 모델을 만든다.

        cr_all/cb_all(샘플을 뜬 프레임 전체)을 주면 비율 히스토그램(Swain & Ballard)을 쓴다:
        R = P(색 | 피부) / P(색 | 전체). 배경에도 흔한 피부 비슷한 색의 점수를 낮춰준다.
        단, 얼굴/팔도 피부색이라 손 색까지 깎여서 실측에서는 오히려 나빴다(재현율 36% vs 93%).
        그래서 검출기는 비율 없이 쓰고, 이 옵션은 비교 실험용으로 남긴다.
        """
        skin = _blur_hist(_hist2d(cr_skin, cb_skin), blur)
        skin /= skin.sum()
        if cr_all is not None:
            allh = _blur_hist(_hist2d(cr_all, cb_all), blur)
            allh /= allh.sum()
            h = np.where(skin > 0, skin / np.maximum(allh, 1e-12), 0.0)
        else:
            h = skin
        # 최댓값으로 나누면 샘플에 한두 번 나온 가장자리 색이 기준이 되어 손 대부분이 낮게 나온다.
        # 샘플 픽셀 점수의 중앙값을 1 로 맞추고 1 에서 자른다.
        sample_scores = h[cr_skin >> SHIFT, cb_skin >> SHIFT]
        scale = float(np.median(sample_scores)) or float(h.max())
        return cls(np.minimum(h / scale, 1.0))

    def union(self, other):
        """두 모델 중 큰 확률을 쓴다. 손바닥 샘플에 없던 손등/마디 색을 기본 범위로 메울 때 쓴다."""
        return SkinModel(np.maximum(self.hist, other.hist))

    def backproject(self, cr, cb):
        """역투영: 각 픽셀의 (Cr, Cb) 칸을 조회해 피부 확률(0~1) 영상을 만든다."""
        return self.hist[cr >> SHIFT, cb >> SHIFT]

    def save(self, path):
        np.save(path, self.hist)

    @classmethod
    def load(cls, path):
        return cls(np.load(path))


class BackgroundModel:
    """손이 없는 장면의 평균 영상을 기억했다가, 달라진 부분만 전경으로 본다.

    웹캠 자동 노출 때문에 손이 들어오면 화면 전체 밝기가 바뀌므로,
    밝기 차이에서 중앙값(전역 변화)을 빼고 판단한다.
    """

    def __init__(self, y_thresh=28, c_thresh=14, learn_rate=0.02):
        self.y_thresh, self.c_thresh, self.learn_rate = y_thresh, c_thresh, learn_rate
        self.mean = None          # 3xHxW float32 (Y, Cr, Cb)
        self._acc, self._n = None, 0

    @property
    def ready(self):
        return self.mean is not None

    def reset(self):
        self.mean, self._acc, self._n = None, None, 0

    def accumulate(self, y, cr, cb, frames_needed=20):
        """빈 장면 프레임을 모아 평균낸다. 충분히 모이면 True."""
        cur = np.stack([y, cr, cb]).astype(np.float32)
        if self._acc is None or self._acc.shape != cur.shape:
            self._acc, self._n = np.zeros_like(cur), 0
        self._acc += cur
        self._n += 1
        if self._n >= frames_needed:
            self.mean = self._acc / self._n
            self._acc, self._n = None, 0
            return True
        return False

    def foreground(self, y, cr, cb):
        if self.mean is None or self.mean.shape[1:] != y.shape:
            return np.ones(y.shape, bool)
        dy = y.astype(np.float32) - self.mean[0]
        dy -= np.median(dy)  # 자동 노출로 인한 전역 밝기 변화 보정
        dc = np.abs(cr - self.mean[1]) + np.abs(cb - self.mean[2])
        return (np.abs(dy) > self.y_thresh) | (dc > self.c_thresh)

    def update(self, y, cr, cb, fg_mask):
        """손이 아닌 곳만 천천히 갱신해 조명이 서서히 바뀌는 것을 따라간다."""
        if self.mean is None or self.mean.shape[1:] != y.shape:
            return
        cur = np.stack([y, cr, cb]).astype(np.float32)
        a = self.learn_rate * (~fg_mask)
        self.mean += (cur - self.mean) * a


def otsu_threshold(values, bins=256):
    """Otsu 방법: 두 집단의 클래스 간 분산이 최대가 되는 임계값. values 는 0~1 실수."""
    hist = np.bincount(np.clip((values.ravel() * (bins - 1)).astype(np.int64), 0, bins - 1),
                       minlength=bins).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(bins))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b = np.nan_to_num(sigma_b)
    return float(np.argmax(sigma_b)) / (bins - 1)
