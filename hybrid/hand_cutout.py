"""현재 손 관절 주변의 피부만 RGBA로 표시한다. 기존 검출/클릭 판정은 변경하지 않는다."""
from dataclasses import dataclass

import numpy as np

from pointer.color import bgr_to_ycrcb
from pointer.segment import SkinModel
from pointer.shape import convex_hull


@dataclass(frozen=True)
class HandCutout:
    rgba: np.ndarray
    tip: tuple
    frame_size: tuple
    pixel_step: int
    timestamp: float


def make_hand_cutout(frame, landmarks, timestamp, skin=None):
    """전체 배경 대신 손바닥/손가락 주변의 피부만 남긴다. 손실 관측은 표시하지 않는다."""
    if landmarks is None or len(landmarks) != 21:
        return None
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return None
    if not ((points[8, :2] >= 0).all() and (points[8, :2] <= 1).all()):
        return None
    height, width = frame.shape[:2]
    points = points[:, :2] * (width, height)
    palm_width = np.linalg.norm(points[5] - points[17])
    if palm_width < 4:
        return None
    radius = max(4.0, palm_width * 0.13)
    lo = np.maximum(0, np.floor(points.min(axis=0) - radius * 2)).astype(int)
    hi = np.minimum((width, height), np.ceil(points.max(axis=0) + radius * 2 + 1)).astype(int)
    x0, y0 = lo
    x1, y1 = hi
    if x1 <= x0 or y1 <= y0:
        return None
    step = max(1, int(np.ceil(max(x1 - x0, y1 - y0) / 320)))
    crop = np.ascontiguousarray(frame[y0:y1:step, x0:x1:step])
    local = (points - lo) / step
    radius /= step
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    xx, yy = xx.astype(np.float32), yy.astype(np.float32)
    palm = local[[0, 1, 2, 5, 9, 13, 17]]
    hull = palm[convex_hull(palm)]
    if len(hull) < 3:
        return None
    positive = np.ones(xx.shape, bool)
    negative = positive.copy()
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        cross = (b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0])
        positive &= cross >= 0
        negative &= cross <= 0
    geometry = positive | negative
    for chain in ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                  (13, 14, 15, 16), (17, 18, 19, 20)):
        for first, second in zip(chain, chain[1:]):
            a, b = local[first], local[second]
            delta = b - a
            length2 = max(float(delta @ delta), 1e-6)
            fraction = np.clip(((xx - a[0]) * delta[0] + (yy - a[1]) * delta[1]) / length2, 0, 1)
            distance2 = (xx - a[0] - fraction * delta[0]) ** 2 + (yy - a[1] - fraction * delta[1]) ** 2
            geometry |= distance2 <= radius ** 2
    _, cr, cb = bgr_to_ycrcb(crop)
    model = SkinModel.fallback() if skin is None else skin.union(SkinModel.fallback())
    mask = geometry & (model.backproject(cr, cb) >= 0.12)
    if not mask.any():
        return None
    rgba = np.empty((*crop.shape[:2], 4), np.uint8)
    rgba[..., :3] = np.where(mask[..., None], crop[..., ::-1], 0)
    rgba[..., 3] = mask.astype(np.uint8) * 255
    return HandCutout(rgba, tuple(local[8]), (width, height), step, timestamp)


def hand_rect(hand, pointer, screen_size):
    """검지 끝을 출력 커서에 고정하는 영상 사각형. DPI 변환은 Qt 논리 좌표로 통일한다."""
    fw, fh = hand.frame_size
    scale = min(screen_size[0] / fw, screen_size[1] / fh) * hand.pixel_step
    height, width = hand.rgba.shape[:2]
    return (pointer[0] - hand.tip[0] * scale, pointer[1] - hand.tip[1] * scale,
            width * scale, height * scale)
