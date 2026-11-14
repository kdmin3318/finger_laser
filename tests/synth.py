"""테스트용 합성 손 영상. (그리기에는 OpenCV 를 쓰지만, 테스트 데이터 생성일 뿐 구현 코드는 아니다.)"""
import math

import cv2
import numpy as np

SKIN_BGR = (120, 150, 205)
BG_BGR = (70, 95, 60)


def hand_mask(h=180, w=320, center=(160, 115), palm=(30, 36), fingers=(-90,),
              finger_len=70, finger_w=14, arm=True):
    """손바닥(타원) + 손가락(두꺼운 선, 각도는 도 단위, -90 = 위쪽) + 팔."""
    m = np.zeros((h, w), np.uint8)
    cx, cy = center
    cv2.ellipse(m, center, palm, 0, 0, 360, 1, -1)
    tips = []
    for ang in fingers:
        a = math.radians(ang)
        start = (int(cx + 0.6 * palm[0] * math.cos(a)), int(cy + 0.6 * palm[1] * math.sin(a)))
        tip = (int(cx + finger_len * math.cos(a)), int(cy + finger_len * math.sin(a)))
        cv2.line(m, start, tip, 1, finger_w)
        tips.append((tip[0], tip[1]))
    if arm:
        cv2.rectangle(m, (cx - 22, cy + 20), (cx + 22, h - 1), 1, -1)
    return m.astype(bool), tips


def render(mask, noise=6, seed=0):
    """마스크를 피부색 손 + 배경 컬러 영상으로 만든다(BGR)."""
    rng = np.random.default_rng(seed)
    img = np.empty(mask.shape + (3,), np.float32)
    img[:] = BG_BGR
    img[mask] = SKIN_BGR
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
