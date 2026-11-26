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
    classic = Detection(tip=classic_tip, fingers=1, hand_mask=mask)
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


@pytest.mark.parametrize("points", [None, landmarks((-0.3, 0.3)), landmarks((float("nan"), 0.3))])
def test_missing_invalid_or_outside_landmarks_fall_back(monkeypatch, points):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(tip=(0.85, 0.4), fingers=1))
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.3, 0.3), fingers=1)
    detector = HybridDetector(region=(0.62, 0.05, 1, 1), landmark_detector=mp)
    out = detector.detect(np.zeros((72, 128, 3), np.uint8))
    assert out.tip == (0.85, 0.4)
    assert out.landmarks is None
    assert out.source == "classic"


def test_ambiguous_classic_fingers_do_not_pull_reliable_mediapipe_index(monkeypatch):
    contour = np.array([[25, 5], [20, 7], [2, 24]])
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(
        tip=(0.1, 0.9), fingers=2, contour=contour))
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=2)
    detector = HybridDetector(landmark_detector=mp)
    out = detector.detect(np.zeros((100, 100, 3), np.uint8))
    assert out.source == "mediapipe"
    assert out.tip == pytest.approx((0.8, 0.3))


def test_bent_index_cannot_activate_even_when_baseline_reports_one_finger(monkeypatch):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection())
    points = landmarks((0.8, 0.65))
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.8, 0.65), fingers=1)
    out = HybridDetector(landmark_detector=mp).detect(np.zeros((72, 128, 3), np.uint8))
    assert not out.active
    assert out.finger_states[0] == "bent"
    assert out.landmarks is not None  # 클릭 모듈에는 현재 굽힘을 전달한다.


def test_short_landmark_dropout_uses_aligned_classic_motion_then_reports_loss(monkeypatch):
    now = [1.0]
    classic = [Detection(tip=(0.82, 0.32), fingers=1)]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((72, 128, 3), np.uint8)
    first = detector.detect(frame)
    mp.landmarks = None
    now[0] += 0.03
    classic[0] = Detection(tip=(0.83, 0.32), fingers=1)
    short = detector.detect(frame)
    assert short.tip == pytest.approx((first.tip[0] + 0.01, first.tip[1]))
    assert short.tracking_state == "fallback"
    assert short.finger_states is None
    now[0] += 0.3
    assert detector.detect(frame).tracking_state == "lost"
    now[0] += 0.03
    mp.landmarks = landmarks()
    assert detector.detect(frame).tracking_state == "tracked"


def test_unmatched_classic_hand_cannot_jump_during_landmark_dropout(monkeypatch):
    now = [1.0]
    classic = [Detection()]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((72, 128, 3), np.uint8)
    first = detector.detect(frame)
    now[0] += 0.03
    mp.landmarks = None
    classic[0] = Detection(tip=(0.2, 0.8), fingers=1)
    coast = detector.detect(frame)
    assert coast.tip == first.tip
    assert coast.source == "held"


def test_fusion_disappearing_does_not_remove_offset_in_one_step(monkeypatch):
    now = [1.0]
    classic = [Detection(tip=(0.85, 0.3), fingers=1)]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((72, 128, 3), np.uint8)
    first = detector.detect(frame)
    classic[0] = Detection()
    now[0] += 0.03
    second = detector.detect(frame)
    assert 0.8 < second.tip[0] < first.tip[0]
    assert abs(second.tip[0] - first.tip[0]) < 0.005
    assert second.timings["total"] >= second.timings["classic_total"] + second.timings["mediapipe_total"]


def test_continuous_verified_classic_fallback_is_not_mistaken_for_hand_loss(monkeypatch):
    now = [1.0]
    classic = [Detection(tip=(0.8, 0.3), fingers=1)]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((72, 128, 3), np.uint8)
    detector.detect(frame)
    mp.landmarks = None
    for i in range(30):
        now[0] += 0.03
        classic[0] = Detection(tip=(0.8 + i * 0.003, 0.3), fingers=1)
        out = detector.detect(frame)
        assert out.tracking_state == "fallback"
        assert out.tip == pytest.approx(classic[0].tip)
        assert out.finger_states is None
    classic[0] = Detection()
    now[0] += 0.03
    assert detector.detect(frame).tracking_state == "coasting"
    now[0] += 0.3
    assert detector.detect(frame).tracking_state == "lost"


def test_valid_mediapipe_hand_outside_classic_crop_is_not_discarded(monkeypatch):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(tip=(0.9, 0.8), fingers=1))
    points = landmarks()
    for point in points:
        point.x -= 0.5
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.3, 0.3), fingers=1)
    out = HybridDetector(region=(0.62, 0.05, 1, 1), landmark_detector=mp).detect(np.zeros((720, 1280, 3), np.uint8))
    assert out.source == "mediapipe" and out.tracking_state == "tracked"
    assert out.tip == pytest.approx((0.3, 0.3))
    assert out.raw_classic == (0.9, 0.8) and out.raw_mediapipe == (0.3, 0.3)


def test_fast_coherent_hand_motion_does_not_become_false_dropout(monkeypatch):
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection())
    points = landmarks()
    mp = Mock(landmarks=points)
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp)
    frame = np.zeros((720, 1280, 3), np.uint8)
    detector.detect(frame)
    for point in points:
        point.x -= 0.3
    mp.detect.return_value = Detection(tip=(0.5, 0.3), fingers=1)
    out = detector.detect(frame)
    assert out.tracking_state == "tracked"
    assert out.tip == pytest.approx((0.5, 0.3))
    assert out.finger_metrics is not None and out.finger_vectors is not None


@pytest.mark.parametrize("width,height", [(1280, 720), (640, 360)])
def test_classic_processing_pixels_and_mediapipe_full_frame_coordinates_match(monkeypatch, width, height):
    # ROI crop 원점(.6w,.1h), 처리 픽셀 중심을 전체 프레임 정규화 좌표로 바꾼다.
    region, scale = (0.6, 0.1, 1, 1), 4
    cx, cy = round(0.2 * width / scale - 0.5), round(0.2 * height / scale - 0.5)
    expected = ((int(region[0] * width) + (cx + 0.5) * scale) / width,
                (int(region[1] * height) + (cy + 0.5) * scale) / height)
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection(
        tip=expected, fingers=1, contour=np.array([[cx, cy]])))
    mp = Mock(landmarks=landmarks(expected))
    mp.detect.return_value = Detection(tip=expected, fingers=1)
    out = HybridDetector(region=region, landmark_detector=mp).detect(np.zeros((height, width, 3), np.uint8))
    assert out.raw_classic == pytest.approx(out.raw_mediapipe)
    assert out.fused_tip == pytest.approx(expected)


def test_tracker_mirrors_once_and_both_detectors_receive_identical_frame(monkeypatch):
    from apps import overlay
    seen = []
    monkeypatch.setattr(ClassicDetector, "detect", lambda self, frame: seen.append(("classic", frame.copy())) or Detection())
    mp = Mock(landmarks=None)
    mp.detect.side_effect = lambda frame: seen.append(("mp", frame.copy())) or Detection()
    detector = HybridDetector(landmark_detector=mp)
    tracker = overlay.Tracker(overlay.POINT_ROI, lambda: detector)
    original = np.zeros((72, 128, 3), np.uint8)
    original[..., 0] = np.arange(128, dtype=np.uint8)
    reads = [0]
    def read():
        reads[0] += 1
        if reads[0] == 3:
            tracker.stop_event.set()
        return True, original.copy()
    camera = Mock()
    camera.read.side_effect = read
    monkeypatch.setattr(overlay, "open_camera", lambda: camera)
    tracker.run()
    assert tracker.error is None
    for i in range(0, len(seen), 2):
        np.testing.assert_array_equal(seen[i][1], seen[i + 1][1])
        np.testing.assert_array_equal(seen[i][1], original[:, ::-1])
    assert tracker.latest_tracking_sample().frame_size == (128, 72)
    camera.release.assert_called_once()


def test_old_fusion_offset_cannot_push_valid_mediapipe_out_of_camera_bounds(monkeypatch):
    now = [1.0]
    classic = [Detection(tip=(0.95, 0.3), fingers=1)]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks((0.9, 0.3)))
    mp.detect.return_value = Detection(tip=(0.9, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert detector.detect(frame).source == "fused"
    classic[0] = Detection()
    mp.landmarks = landmarks((0.999, 0.3))
    mp.detect.return_value = Detection(tip=(0.999, 0.3), fingers=1)
    now[0] += 0.03
    out = detector.detect(frame)
    assert out.tip == pytest.approx((0.999, 0.3))
    assert out.rejection == "invalid_fusion_correction"


def test_classic_displacement_cannot_accumulate_outside_normalized_camera(monkeypatch):
    now = [1.0]
    classic = [Detection(tip=(0.98, 0.3), fingers=1)]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: classic[0])
    mp = Mock(landmarks=landmarks((0.995, 0.3)))
    mp.detect.return_value = Detection(tip=(0.995, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((720, 1280, 3), np.uint8)
    initial = detector.detect(frame).tip
    classic[0] = Detection(tip=(1.0, 0.3), fingers=1)
    mp.landmarks = None
    now[0] += 0.03
    out = detector.detect(frame)
    assert out.tip == initial
    assert out.rejection == "invalid_classic_fallback"


def test_two_hundred_ms_landmark_gap_holds_index_without_inventing_finger_states(monkeypatch):
    now = [1.0]
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection())
    mp = Mock(landmarks=landmarks())
    mp.detect.return_value = Detection(tip=(0.8, 0.3), fingers=1)
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((72, 128, 3), np.uint8)
    first = detector.detect(frame)
    mp.landmarks = None
    now[0] += 0.2
    held = detector.detect(frame)
    assert held.tracking_state == "coasting" and held.tip == first.tip
    assert held.finger_states is None and held.rejection == "missing_landmarks"
    now[0] += 0.1
    assert detector.detect(frame).tracking_state == "lost"


@pytest.mark.parametrize("button", ["left", "right"])
@pytest.mark.parametrize("reject_cursor", [False, True])
def test_real_landmark_metrics_allow_middle_lock_and_click_with_pose_jitter(monkeypatch, button, reject_cursor):
    import math
    from hybrid.tracking import TrackingSample
    from tests.test_mouse import setup_controller
    controller, backend, now = setup_controller()
    monkeypatch.setattr(ClassicDetector, "detect", lambda *_: Detection())
    mp = Mock()
    detector = HybridDetector(landmark_detector=mp, clock=lambda: now[0])
    frame = np.zeros((720, 1280, 3), np.uint8)

    def publish(index_angle, middle_angle):
        points = landmarks((0.45, 0.25))
        points[0] = SimpleNamespace(x=0.5, y=0.9, z=0)
        for mcp, pip, tip, x, angle in ((5, 6, 8, 0.45, index_angle), (9, 10, 12, 0.55, middle_angle)):
            points[mcp] = SimpleNamespace(x=x, y=0.65, z=0)
            points[pip] = SimpleNamespace(x=x, y=0.45, z=0)
            theta = math.radians(angle)
            points[tip] = SimpleNamespace(x=x + 0.2 * math.sin(theta) / (1280 / 720),
                                         y=0.45 + 0.2 * math.cos(theta), z=0)
        mp.landmarks = points
        mp.detect.return_value = Detection(tip=(points[8].x, points[8].y), fingers=1)
        out = detector.detect(frame)
        controller.update(TrackingSample(now[0], out.tip, out.finger_states, out.source,
                                        out.tracking_state, metrics=out.finger_metrics,
                                        raw_mediapipe=out.raw_mediapipe, rejection=out.rejection))
        now[0] += 0.03
        return out

    for _ in range(10):
        publish(180, 60)
    anchor = controller.output_position
    for i in range(10):
        out = publish(180, 146 if i % 2 == 0 else 139)
        assert out.finger_states[1] == "extended"
    assert controller.gesture.ready and controller.click_anchor == anchor
    if reject_cursor:
        # 좌표 필터가 거절해도 현재 프레임의 유효한 관절 관측은 보존한다.
        monkeypatch.setattr(detector.index_tracker, "update", lambda *args, **kwargs: None)
    for i in range(20):
        out = publish(110 if i % 3 == 0 else 120, 139) if button == "left" else publish(180, 110 if i % 3 == 0 else 120)
        if reject_cursor:
            assert out.tracking_state == "pose_only" and out.finger_states is not None
            assert out.landmarks is not None and out.rejection == "isolated_tip_jump"
        assert controller.output_position == anchor
    backend.click.assert_called_once_with(button)
    assert controller.last_click_position == anchor
