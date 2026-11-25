from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtWidgets import QApplication

from apps.overlay import LaserOverlay, Tracker
from hybrid.hand_cutout import hand_rect, make_hand_cutout
from pointer.detector import ClassicDetector


def hand_landmarks():
    xy = [(0.5, .9), (.4, .8), (.32, .7), (.25, .62), (.18, .55),
          (.42, .6), (.42, .4), (.42, .25), (.42, .15),
          (.52, .6), (.52, .38), (.52, .2), (.52, .08),
          (.62, .63), (.62, .43), (.62, .29), (.62, .18),
          (.7, .68), (.74, .55), (.76, .44), (.78, .35)]
    return tuple((x, y, 0) for x, y in xy)


def test_skin_and_geometry_remove_background_even_if_background_is_skin_colored():
    frame = np.full((480, 640, 3), (80, 130, 190), np.uint8)
    hand = make_hand_cutout(frame, hand_landmarks(), 1.25)
    assert hand is not None and hand.timestamp == 1.25
    alpha = hand.rgba[..., 3]
    assert alpha.max() == 255 and alpha.min() == 0
    x, y = (round(v) for v in hand.tip)
    assert alpha[y, x] == 255
    assert not alpha[0, 0] and not alpha[-1, -1]
    assert max(hand.rgba.shape[:2]) <= 320


@pytest.mark.parametrize("points", [None, (), ((float("nan"), 0, 0),) * 21,
                                   ((2, 2, 0),) * 21, ((0.5, 0.5, 0),) * 21])
def test_missing_invalid_or_degenerate_hand_is_not_displayed(points):
    assert make_hand_cutout(np.zeros((480, 640, 3), np.uint8), points, 1) is None


@pytest.mark.parametrize("size,pointer", [((1440, 900), (900, 600)), ((1440, 900), (-500, 200)),
                                         ((2880, 1800), (1700, 1200))])
def test_cutout_fingertip_uses_exact_output_cursor_even_when_locked_or_scaled(size, pointer):
    hand = make_hand_cutout(np.full((480, 640, 3), (80, 130, 190), np.uint8), hand_landmarks(), 1)
    x, y, w, h = hand_rect(hand, pointer, size)
    assert (x + hand.tip[0] * w / hand.rgba.shape[1],
            y + hand.tip[1] * h / hand.rgba.shape[0]) == pytest.approx(pointer)


def test_desktop_hand_has_transparent_background_and_does_not_intercept_mouse(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    laser = LaserOverlay(SimpleNamespace(geometry=lambda: QRect(0, 0, 640, 480)))
    hand = make_hand_cutout(np.full((480, 640, 3), (80, 130, 190), np.uint8), hand_landmarks(), 1)
    laser.set_hand(hand)
    laser.step(QPointF(320, 120), True, immediate=True)
    laser.alpha = 1
    laser.show()
    app.processEvents()
    shot = laser.grab().toImage()
    assert shot.pixelColor(0, 0).alpha() == 0
    assert shot.pixelColor(320, 120).red() > 200
    assert laser.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert laser.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert laser.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert laser.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    laser.set_hand(None)
    assert laser.hand_image is None
    laser.deleteLater()
    app.processEvents()


def test_atomic_render_bundle_keeps_cutout_and_sample_together():
    tracker = Tracker((0, 0, 1, 1), ClassicDetector)
    hand = make_hand_cutout(np.full((480, 640, 3), (80, 130, 190), np.uint8), hand_landmarks(), 2)
    with tracker.lock:
        tracker.interaction = (2, (.42, .15), ("extended", "bent", "bent", "bent"))
        tracker.hand_cutout = hand
    bundle = tracker.latest_render_bundle()
    assert len(tracker.latest_bundle()) == 6
    assert bundle[-1] is hand and bundle[-2].timestamp == hand.timestamp


def test_camera_worker_publishes_cutout_from_same_frame_without_changing_classic_api(monkeypatch):
    from unittest.mock import Mock
    from apps import overlay
    from hybrid.detector import HybridDetection
    detector = ClassicDetector()
    detector.detect = Mock(return_value=HybridDetection(tip=(.42, .15), fingers=1,
        landmarks=hand_landmarks(), finger_states=("extended", "bent", "bent", "bent")))
    tracker = Tracker((0, 0, 1, 1), lambda: detector)
    tracker.want_hand = True
    camera = Mock()
    def read():
        tracker.stop_event.set()
        return True, np.full((480, 640, 3), (80, 130, 190), np.uint8)
    camera.read.side_effect = read
    monkeypatch.setattr(overlay, "open_camera", lambda: camera)
    tracker.run()
    assert tracker.error is None
    *_, sample, hand = tracker.latest_render_bundle()
    assert hand is not None and hand.timestamp == sample.timestamp
    assert hand.frame_size == sample.frame_size == (640, 480)
    assert len(tracker.latest()) == 5 and len(tracker.latest_bundle()) == 6
    camera.release.assert_called_once()
