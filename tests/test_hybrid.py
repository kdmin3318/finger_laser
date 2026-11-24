from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hybrid.detector import HybridDetector
from pointer.detector import ClassicDetector, Detection


def landmarks(tip=(0.8, 0.3)):
    points = [SimpleNamespace(x=0.8, y=0.8, z=0.0) for _ in range(21)]
    points[5] = SimpleNamespace(x=0.8, y=0.6, z=0.0)
    points[6] = SimpleNamespace(x=0.8, y=0.45, z=0.0)
    points[8] = SimpleNamespace(x=tip[0], y=tip[1], z=0.0)
    for mcp, pip, end in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
        points[mcp] = SimpleNamespace(x=0.85, y=0.6, z=0.0)
        points[pip] = SimpleNamespace(x=0.85, y=0.5, z=0.0)
        points[end] = SimpleNamespace(x=0.85, y=0.64, z=0.0)
    return points


@pytest.mark.parametrize("classic_tip,source", [((0.82, 0.32), "fused"),
                                               ((0.7, 0.7), "mediapipe"),
                                               (None, "mediapipe")])
def test_fusion_uses_only_nearby_classic_tip(monkeypatch, classic_tip, source):
    mask = np.ones((10, 10), bool)
    classic = Detection(tip=classic_tip, fingers=4, hand_mask=mask)
    detect = Mock(return_value=classic)
    monkeypatch.setattr(ClassicDetector, "detect", detect)
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp)

    out = detector.detect(np.zeros((72, 128, 3), np.uint8))

    assert out.source == source
    assert out.active
    assert out.hand_mask is mask
    assert len(out.landmarks) == 21
    expected = (0.805, 0.305) if source == "fused" else (0.8, 0.3)
    assert out.tip == pytest.approx(expected)
    detect.assert_called_once()
    detector.close()
    mp.close.assert_called_once()


@pytest.mark.parametrize("points", [None, landmarks((0.3, 0.3)), landmarks((float("nan"), 0.3))])
def test_missing_invalid_or_outside_landmarks_fall_back(monkeypatch, points):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(tip=(0.85, 0.4), fingers=1))
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.3, 0.3), fingers=1)
    detector = HybridDetector(region=(0.62, 0.05, 1, 1), landmark_detector=mp)
    out = detector.detect(np.zeros((72, 128, 3), np.uint8))
    assert out.tip == (0.85, 0.4)
    assert out.landmarks is None
    assert out.source == "classic"


def test_fusion_picks_contour_near_index_instead_of_another_fingertip(monkeypatch):
    contour = np.array([[25, 5], [20, 7], [2, 24]])
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(
        tip=(0.1, 0.9), fingers=2, contour=contour))
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=2)
    detector = HybridDetector(landmark_detector=mp)
    out = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert out.source == "fused"
    assert out.tip == pytest.approx((0.805, 0.3))


def test_bent_index_cannot_activate_even_when_baseline_reports_one_finger(monkeypatch):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection())
    points = landmarks((0.8, 0.65))
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.8, 0.65), fingers=1)
    out = HybridDetector(landmark_detector=mp).detect(np.zeros((72, 128, 3), np.uint8))
    assert not out.active
    assert out.finger_states[0] == "bent"
    assert out.landmarks is not None  # 클릭 모듈에는 현재 굽힘을 전달한다.
