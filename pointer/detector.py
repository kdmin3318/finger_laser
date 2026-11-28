"""고전 영상처리 손끝 검출 파이프라인.

프레임(BGR, 좌우 반전된 상태)
 -> 탐색 영역 자르기, 축소              (color.downscale)
 -> YCrCb 변환                          (color.bgr_to_ycrcb)
 -> 피부 확률(역투영) & 배경 차분        (segment)
 -> 열림/닫힘, 연결 요소 중 손 고르기     (morph)
 -> 윤곽, 볼록 껍질, 결함, 손바닥, 손가락 수, 손끝 (shape)
"""
import time
from dataclasses import dataclass, field

import numpy as np

from . import color, morph, segment, shape
from .pinch import fingertip_pair


@dataclass
class Detection:
    tip: tuple | None = None          # 전체 프레임 기준 정규화 좌표 (0~1)
    fingers: int = 0                  # 펴진 손가락 수
    # 아래는 디버그/시각화용 (처리 해상도 좌표)
    prob: np.ndarray | None = None
    raw_mask: np.ndarray | None = None
    hand_mask: np.ndarray | None = None
    contour: np.ndarray | None = None
    hull: np.ndarray | None = None
    defects: list = field(default_factory=list)
    palm: tuple | None = None         # (cx, cy, r)
    circle_r: float = 0.0
    tip_px: tuple | None = None
    timings: dict = field(default_factory=dict)
    pair: tuple | None = None         # 꼬집기 옵션에서만 찾는 (검지 후보, 엄지 후보), 처리 좌표. 미리보기 표시용
    top_width: float = 0.0            # 손바닥 위쪽(손가락 자리)의 손 폭 / 손바닥 반경

    # 손가락을 붙여서 편 손은 손가락 사이가 안 보여 손가락 수로는 1~2개로 세어진다. 폭으로 따로 본다.
    # 실측(2026-11-26 녹화): 검지 하나 0.5~0.6, 꼬집은 손 0.5~0.8, 편 손 1.65~1.95, 빠르게 움직여 번진 편 손 1.2~1.5
    OPEN_WIDTH = 1.15

    @property
    def open_hand(self):
        """손을 편 상태(손가락 세 개 폭 이상). 손가락을 붙이고 있어도 된다."""
        return self.fingers >= 3 or self.top_width >= self.OPEN_WIDTH

    @property
    def active(self):
        """검지 하나만 폈을 때만 포인터를 켠다."""
        return self.tip is not None and self.fingers == 1 and not self.open_hand


class ClassicDetector:
    def __init__(self, region=(0.0, 0.0, 1.0, 1.0), scale=4, skin=None,
                 skin_thresh=0.12, open_r=1, close_r=2, min_area=0.01, circle_factor=2.0,
                 finger_min_width=0.4, pinch=False):
        self.region = region            # 탐색 영역(정규화). 밖은 보지 않는다(얼굴 제외용)
        self.scale = scale              # 처리 해상도 축소 배율
        self.skin = skin or segment.SkinModel.fallback()
        self.skin_thresh = skin_thresh
        self.open_r, self.close_r = open_r, close_r
        self.min_area = min_area        # 탐색 영역 대비 최소 손 면적 비율
        # 손가락 세는 원 반경 = 손바닥 내접원 반경 x 이 값. 접힌 손가락 마디(~1.3배)보다 바깥,
        # 편 손가락 끝(~3배)보다 안쪽이어야 한다.
        self.circle_factor = circle_factor
        self.finger_min_width = finger_min_width  # 손바닥 반경 대비 손가락 최소 폭(마디 혹 제거)
        self.bg = segment.BackgroundModel()
        self.prev_center = None
        self.pinch = pinch

    # ---- 준비 단계 ----
    def _crop(self, frame):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.region
        px0, py0 = int(x0 * w), int(y0 * h)
        px1, py1 = int(x1 * w), int(y1 * h)
        return frame[py0:py1, px0:px1], (px0, py0, w, h)

    def _prep(self, frame):
        crop, geo = self._crop(frame)
        small = color.downscale(crop, self.scale)
        return color.bgr_to_ycrcb(small), geo

    def sample_skin(self, frame, box):
        """box(전체 프레임 정규화 좌표) 안의 손바닥으로 피부 모델을 만든다.

        손바닥 샘플 히스토그램과 기본 피부 범위의 합집합을 쓴다. 검지를 세우면 카메라에 손등과
        접힌 마디가 보이는데, 이 색은 손바닥 샘플에 없어서 샘플만 쓰면 손이 조각나 잡힌다.
        """
        h, w = frame.shape[:2]
        bx0, by0, bx1, by1 = box
        patch = frame[int(by0 * h):int(by1 * h), int(bx0 * w):int(bx1 * w)]
        _, cr_s, cb_s = color.bgr_to_ycrcb(patch)
        sample = segment.SkinModel.from_samples(cr_s, cb_s)
        self.skin = sample.union(segment.SkinModel.fallback())
        return self.skin

    def add_background(self, frame, frames_needed=20):
        """손이 없는 장면을 여러 장 모아 배경으로 기억한다. 다 모이면 True."""
        (y, cr, cb), _ = self._prep(frame)
        return self.bg.accumulate(y, cr, cb, frames_needed)

    # ---- 검출 ----
    def detect(self, frame):
        t = {}
        t0 = time.perf_counter()
        (y, cr, cb), (px0, py0, fw, fh) = self._prep(frame)
        t["prep"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        prob = morph.box_mean(self.skin.backproject(cr, cb), 1)
        skin_mask = prob > self.skin_thresh
        fg = self.bg.foreground(y, cr, cb)
        raw = skin_mask & fg
        t["segment"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        clean = morph.closing(morph.opening(raw, self.open_r), self.close_r)
        comps = morph.label_components(clean)
        hand_idx = self._pick_hand(comps, clean.shape)
        t["morph"] = time.perf_counter() - t0

        det = Detection(prob=prob, raw_mask=raw, timings=t)
        if hand_idx is None:
            self.prev_center = None
            self.bg.update(y, cr, cb, morph.dilate(raw, 3))
            return det

        t0 = time.perf_counter()
        hand = morph.component_mask(comps, hand_idx, clean.shape)
        det.hand_mask = hand
        contour = shape.trace_contour(hand)
        det.contour = contour
        if len(contour) >= 3:
            hull = shape.convex_hull(contour)
            det.hull = hull
            palm = shape.palm_center(hand)
            if palm is not None:
                cx, cy, r = palm
                det.palm = palm
                deep = max(2.0, 0.8 * r)
                # 가까워진 두 손끝 사이에는 얕은 골만 남기도 한다. 기존 미리보기는 깊은 결함만 표시.
                defects = shape.convexity_defects(contour, hull, min_depth=max(1.5, 0.20 * r) if self.pinch else deep)
                det.defects = [d for d in defects if d[3] >= deep] if self.pinch else defects
                radius = self.circle_factor * max(r, 1.0)
                det.circle_r = radius
                det.fingers, segs = shape.count_fingers(hand, cx, cy, radius, palm_r=r,
                                                        min_width=self.finger_min_width)
                det.top_width = self._top_width(hand, cy, r)
                if self.pinch:
                    det.pair = fingertip_pair(contour, defects, palm, det.fingers, hand.shape)
                tx, ty = shape.find_tip(contour, cx, cy, segs, radius)
                det.tip_px = (tx, ty)
                s = self.scale
                det.tip = ((px0 + (tx + 0.5) * s) / fw, (py0 + (ty + 0.5) * s) / fh)
        self.prev_center = (comps["cx"][hand_idx], comps["cy"][hand_idx])
        t["shape"] = time.perf_counter() - t0

        self.bg.update(y, cr, cb, morph.dilate(raw | hand, 3))
        return det

    @staticmethod
    def _top_width(hand, cy, r):
        """손바닥 중심에서 반경의 1.5~2배 위(손가락 중간 높이) 띠에서 행마다 손 픽셀 수의 중앙값 / 반경."""
        y0, y1 = max(int(round(cy - 2.0 * r)), 0), max(int(round(cy - 1.5 * r)), 0)
        if y1 <= y0 or r <= 0:
            return 0.0
        return float(np.median(hand[y0:y1].sum(axis=1))) / r

    def _pick_hand(self, comps, shape_hw):
        if comps["count"] == 0:
            return None
        areas = comps["areas"]
        ok = areas >= self.min_area * shape_hw[0] * shape_hw[1]
        if not ok.any():
            return None
        score = areas.copy()
        if self.prev_center is not None:
            # 직전 프레임 손 위치 가까운 덩어리를 우선(갑자기 다른 물체로 튀는 것 방지)
            d = np.hypot(comps["cx"] - self.prev_center[0], comps["cy"] - self.prev_center[1])
            score = areas / (1.0 + (d / (0.25 * shape_hw[1])) ** 2)
        score[~ok] = -1
        return int(np.argmax(score))
