import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QEvent, QRect, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from apps import overlay
from pointer.detector import ClassicDetector
from tests.test_gestures import BENT, LEFT


@pytest.fixture
def control(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    app = QApplication.instance() or QApplication([])
    laser = overlay.LaserOverlay(SimpleNamespace(geometry=lambda: QRect(-1920, 0, 1920, 1080)))
    tracker = overlay.Tracker(overlay.POINT_ROI, ClassicDetector)
    tracker.detector = ClassicDetector()
    window = overlay.ControlWindow(tracker, laser, overlay.POINT_ROI, mouse_backend=Mock())
    window.timer.stop()
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    yield window, tracker, now
    window.timer.stop()
    window.deleteLater()
    laser.deleteLater()
    app.processEvents()


def frames(window, tracker, now, states, count):
    for _ in range(count):
        now[0] += 0.03
        tracker.tip = (0.8, 0.3)
        tracker.tip_time = now[0]
        tracker.active = states == LEFT
        tracker.interaction = (now[0], tracker.tip, states)
        window.tick()


def test_qt_timer_path_moves_and_clicks_through_injected_backend(control):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    assert window.mouse.backend.move_to.call_count == 1
    x, y = window.mouse.backend.move_to.call_args.args
    assert -1920 <= x < 0 and 0 <= y < 1080
    frames(window, tracker, now, BENT, 20)
    window.mouse.backend.click.assert_called_once_with("left")
    assert "마우스 켜짐" in window.status.text()


@pytest.mark.parametrize("interrupt", ["calibration", "laser", "mouse", "worker_error"])
def test_qt_control_interruptions_cancel_prepared_click(control, interrupt):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    if interrupt == "calibration":
        window.start_calibration()
    elif interrupt == "laser":
        window.overlay.enabled = False
    elif interrupt == "mouse":
        window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_M,
                                      Qt.KeyboardModifier.NoModifier))
        assert not window.mouse.enabled
    else:
        tracker.error = "camera failed"
    frames(window, tracker, now, BENT, 20)
    window.mouse.backend.click.assert_not_called()


def test_legacy_window_does_not_construct_mouse_controller(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    app = QApplication.instance() or QApplication([])
    laser = overlay.LaserOverlay(SimpleNamespace(geometry=lambda: QRect(0, 0, 1920, 1080)))
    tracker = overlay.Tracker(overlay.POINT_ROI, ClassicDetector)
    window = overlay.ControlWindow(tracker, laser, overlay.POINT_ROI)
    window.timer.stop()
    assert window.mouse is None
    assert len(tracker.latest()) == 5
    window.deleteLater()
    laser.deleteLater()
    app.processEvents()


def test_laser_and_cursor_share_frozen_coordinate_and_bounded_resume(control):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    anchor = window.mouse.output_position
    positions = []
    for states, tip, count in ((BENT, (0.91, 0.43), 20), (LEFT, (0.9, 0.3), 25)):
        for _ in range(count):
            now[0] += 0.016
            tracker.tip, tracker.tip_time = tip, now[0]
            tracker.active = states == LEFT
            tracker.interaction = (now[0], tip, states)
            window.tick()
            position = window.mouse.output_position
            assert window.overlay.pos.x() + window.overlay.x() == position[0]
            assert window.overlay.pos.y() + window.overlay.y() == position[1]
            if states == BENT:
                assert position == anchor
            positions.append(position)
    assert window.mouse.last_click_position == anchor
    assert window.mouse.click_counts == {"left": 1, "right": 0}
    assert all(abs(b[0] - a[0]) <= 40 for a, b in zip(positions, positions[1:]))
