import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QEvent, QRect, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from apps import overlay
from pointer.detector import ClassicDetector
from tests.test_gestures import BENT, LEFT, RIGHT, LEFT_CLICK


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
    frames(window, tracker, now, RIGHT, 10)
    frames(window, tracker, now, LEFT_CLICK, 20)
    window.mouse.backend.click.assert_called_once_with("left")
    assert "마우스 켜짐" in window.status.text()


def test_qt_moving_pointer_can_enter_locked_mode_and_click_when_index_is_bent(control):
    window, tracker, now = control
    for i in range(10):
        now[0] += 0.03
        tip = (0.75 + i * 0.01, 0.3)
        tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
        tracker.interaction = (now[0], tip, LEFT)
        window.tick()
    anchor = window.mouse.output_position
    frames(window, tracker, now, RIGHT, 1)
    assert "LOCKING" in window.status.text()
    assert window.mouse.output_position == anchor
    frames(window, tracker, now, RIGHT, 9)
    assert "LOCKED" in window.status.text() and window.mouse.gesture.ready
    frames(window, tracker, now, LEFT_CLICK, 15)
    window.mouse.backend.click.assert_called_once_with("left")
    assert window.mouse.last_click_position == anchor
    assert (window.overlay.pos.x() + window.overlay.x(), window.overlay.pos.y() + window.overlay.y()) == anchor


@pytest.mark.parametrize("interrupt", ["calibration", "laser", "mouse", "worker_error"])
def test_qt_control_interruptions_cancel_prepared_click(control, interrupt):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    frames(window, tracker, now, RIGHT, 10)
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
    frames(window, tracker, now, RIGHT, 10)
    anchor = window.mouse.output_position
    positions = []
    for states, tip, count in ((LEFT_CLICK, (0.91, 0.43), 20), (BENT, (0.9, 0.43), 20), (LEFT, (0.9, 0.3), 35)):
        for _ in range(count):
            now[0] += 0.016
            tracker.tip, tracker.tip_time = tip, now[0]
            tracker.active = states == LEFT
            tracker.interaction = (now[0], tip, states)
            window.tick()
            position = window.mouse.output_position
            assert window.overlay.pos.x() + window.overlay.x() == position[0]
            assert window.overlay.pos.y() + window.overlay.y() == position[1]
            if states != LEFT:
                assert position == anchor
            positions.append(position)
    assert window.mouse.last_click_position == anchor
    assert window.mouse.click_counts == {"left": 1, "right": 0}
    assert not window.mouse.gesture.holding and positions[-1] != anchor
    assert all(abs(b[0] - a[0]) <= 40 for a, b in zip(positions, positions[1:]))


def test_qt_trace_contains_raw_fused_roi_and_final_coordinates(control, tmp_path):
    import json
    from hybrid.trace import TrackingTrace
    from hybrid.tracking import TrackingSample
    from apps.replay_tracking import replay
    window, tracker, now = control
    path = tmp_path / "qt.jsonl"
    window.trace = TrackingTrace(path, dict(screen_dpr=2.0, mirror_applications=1))
    now[0] += 0.03
    tracker.tip, tracker.tip_time, tracker.active = (0.8, 0.3), now[0], True
    tracker.interaction = (now[0], tracker.tip, LEFT)
    tracker.tracking_sample = TrackingSample(*tracker.interaction, source="fused",
        raw_classic=(0.81, 0.31), raw_mediapipe=(0.8, 0.3), fused_tip=(0.8, 0.3), frame_size=(1280, 720))
    window.tick()
    window.trace.close()
    row = json.loads(path.read_text().splitlines()[1])
    assert row["sample"]["raw_classic"] == [0.81, 0.31]
    assert row["sample"]["frame_size"] == [1280, 720]
    assert row["mapping"]["roi"] == list(window.roi)
    assert row["projection"]["valid"] is True
    assert row["mouse"]["screen"] == list(window.mouse.output_position)
    assert replay(path)["final_screen"] == window.mouse.output_position


def test_ignore_calibration_preserves_saved_file_and_skips_loading(control, monkeypatch, tmp_path):
    window, tracker, now = control
    saved = tmp_path / "saved_calibration.json"
    saved.write_text("private calibration", encoding="utf-8")
    monkeypatch.setattr(overlay, "CALIB_PATH", saved)
    loader = Mock(side_effect=AssertionError("saved calibration must not be loaded"))
    monkeypatch.setattr(overlay, "load_calibration", loader)
    isolated = overlay.ControlWindow(tracker, window.overlay, window.roi, use_saved_calibration=False)
    isolated.timer.stop()
    assert isolated.homography is None
    isolated._restore_preview_points()
    loader.assert_not_called()
    assert saved.read_text(encoding="utf-8") == "private calibration"
    isolated.deleteLater()


def test_scale_change_cancels_old_click_and_invalidates_pixel_calibration_without_deleting_file(control, monkeypatch, tmp_path):
    import numpy as np
    import json
    from hybrid.trace import TrackingTrace
    from apps.replay_tracking import replay
    window, tracker, now = control
    saved = tmp_path / "calibration.json"
    saved.write_text("keep existing calibration", encoding="utf-8")
    monkeypatch.setattr(overlay, "CALIB_PATH", saved)
    path = tmp_path / "scale_change.jsonl"
    window.trace = TrackingTrace(path, {})
    frames(window, tracker, now, LEFT, 10)
    frames(window, tracker, now, RIGHT, 10)
    assert window.mouse.gesture.holding
    window.homography = np.array([[1920, 0, 0], [0, 1080, 0], [0, 0, 1]])
    window.overlay.setGeometry(QRect(0, 0, 2304, 1440))
    monkeypatch.setattr(window.overlay, "devicePixelRatioF", lambda: 1.25)
    frames(window, tracker, now, BENT, 10)
    assert window.homography is None
    window.mouse.backend.click.assert_not_called()
    assert saved.read_text() == "keep existing calibration"
    window.trace.close()
    events = [json.loads(line) for line in path.read_text().splitlines()]
    changed = next(row for row in events if row["event"] == "display_changed")
    assert changed["after"] == [0, 0, 2304, 1440, 1.25]
    assert changed["calibration_invalidated"]
    assert replay(path)["clicks"] == []


def test_monitor_origin_change_keeps_local_homography_but_clears_global_click_anchor(control):
    import numpy as np
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    frames(window, tracker, now, RIGHT, 10)
    h = np.array([[1920, 0, 0], [0, 1080, 0], [0, 0, 1]])
    window.homography = h
    window.calib_err = 0
    window.overlay.setGeometry(QRect(0, 0, 1920, 1080))
    frames(window, tracker, now, BENT, 5)
    assert window.homography is h
    assert window.mouse.click_anchor is None
    window.mouse.backend.click.assert_not_called()


@pytest.mark.parametrize("mode", ["left", "right"])
def test_uncalibrated_default_at_200_percent_tracks_outside_old_roi_and_clicks_prebend(control, mode):
    window, tracker, now = control
    args = overlay.parse_args(["--detector", "hybrid", "--mouse", "--debug-tracking", "--no-camera-background"])
    window.roi = args.roi
    window.overlay.setGeometry(QRect(0, 0, 1440, 900))
    assert window.homography is None and args.ignore_calibration

    def publish(tip, states=LEFT):
        now[0] += 0.03
        tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
        tracker.interaction = (now[0], tip, states)
        window.tick()

    for _ in range(10):
        publish((0.5, 0.5))
    assert window.mouse.output_position == pytest.approx((720, 564), abs=1)
    for _ in range(10):
        publish((0.35, 0.6))
    anchor = window.mouse.output_position
    assert anchor == (463, 698)
    for _ in range(10):
        publish((0.45, 0.7), RIGHT)
        assert window.mouse.output_position == anchor
    for _ in range(15):
        publish((0.6, 0.8), LEFT_CLICK if mode == "left" else LEFT)
    assert window.mouse.last_click_position == anchor
    window.mouse.backend.click.assert_called_once_with(mode)
    assert window.overlay.pos.x() == anchor[0] and window.overlay.pos.y() == anchor[1]


def test_mouse_output_bypasses_legacy_overlay_filter_and_mapping(control, monkeypatch):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    frames(window, tracker, now, RIGHT, 10)
    monkeypatch.setattr(overlay, "map_to_screen", Mock(side_effect=AssertionError("legacy mapping while locked")))
    window.euro = Mock(side_effect=AssertionError("legacy filter while locked"))
    frames(window, tracker, now, LEFT_CLICK, 15)
    window.mouse.backend.click.assert_called_once_with("left")
    assert "LEFT CLICK" in window.status.text()


def test_mouse_default_does_not_load_an_existing_calibration(control, monkeypatch, tmp_path):
    window, tracker, now = control
    saved = tmp_path / "calibration.json"
    saved.write_text("existing saved calibration", encoding="utf-8")
    monkeypatch.setattr(overlay, "CALIB_PATH", saved)
    loader = Mock(side_effect=AssertionError("default mouse must not load saved calibration"))
    monkeypatch.setattr(overlay, "load_calibration", loader)
    isolated = overlay.ControlWindow(tracker, window.overlay, (0, 0, 1, 1), mouse_backend=Mock())
    isolated.timer.stop()
    isolated._restore_preview_points()
    loader.assert_not_called()
    assert saved.read_text(encoding="utf-8") == "existing saved calibration"
    isolated.deleteLater()


@pytest.mark.parametrize("options,roi,ignored", [
    ([], overlay.POINT_ROI, False),
    (["--mouse", "--detector", "hybrid"], (0, 0, 1, 1), True),
    (["--mouse", "--detector", "hybrid", "--use-calibration", "--no-camera-background"], overlay.DEFAULT_MOUSE_ROI, False),
    (["--mouse", "--detector", "hybrid", "--no-camera-background", "--roi", "0.2", "0.1", "0.8", "0.9"], (0.2, 0.1, 0.8, 0.9), True),
    (["--ignore-calibration"], overlay.POINT_ROI, True),
])
def test_mapping_defaults_and_explicit_overrides(options, roi, ignored):
    args = overlay.parse_args(options)
    assert tuple(args.roi) == tuple(roi)
    assert args.ignore_calibration == ignored
    assert tuple(args.region) == overlay.DEFAULT_REGION


def test_200_percent_laser_and_cursor_match_current_actual_index_landmark(control):
    from hybrid.tracking import TrackingSample
    from hybrid.coordinates import map_mouse_point
    window, tracker, now = control
    window.roi = (0, 0, 1, 1)
    window.overlay.setGeometry(QRect(0, 0, 1440, 900))
    for i in range(6):
        now[0] += 0.03
        raw = (0.5 + i * 0.02, 0.4 + i * 0.01)
        fused = (raw[0] + 0.01, raw[1] + 0.015)
        tracker.tip, tracker.tip_time, tracker.active = fused, now[0], True
        tracker.interaction = (now[0], fused, LEFT)
        tracker.tracking_sample = TrackingSample(*tracker.interaction, source="fused", raw_mediapipe=raw)
        window.tick()
        expected = tuple(round(v) for v in map_mouse_point(raw, window.roi, (0, 0, 1440, 900)).screen)
        assert window.mouse.output_position == pytest.approx(expected, abs=12)
        assert (window.overlay.pos.x(), window.overlay.pos.y()) == window.mouse.output_position
        window.mouse.backend.move_to.assert_called_with(*window.mouse.output_position)


def test_default_workspace_continuously_reaches_bottom_right_without_roi_rejections(control):
    window, tracker, now = control
    args = overlay.parse_args(["--detector", "hybrid", "--mouse", "--no-camera-background"])
    window.roi, window.allow_roi_edges = args.roi, args.allow_roi_edges
    window.overlay.setGeometry(QRect(0, 0, 1440, 900))
    positions = []
    for i in range(75):
        now[0] += 0.03
        fraction = min(i / 48, 1)
        tip = (0.5 + 0.47 * fraction, 0.4 + 0.42 * fraction)
        tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
        tracker.interaction = (now[0], tip, LEFT)
        window.tick()
        assert window.mouse.tracking_state == "tracking"
        assert window.last_mapping.valid
        assert (window.overlay.pos.x(), window.overlay.pos.y()) == window.mouse.output_position
        positions.append(window.mouse.output_position)
    assert positions[-1] == (1439, 899)
    assert all(0 <= b[0] - a[0] <= 25 and 0 <= b[1] - a[1] <= 25 for a, b in zip(positions, positions[1:]))
    window.mouse.backend.click.assert_not_called()


def test_original_shortcuts_remain_without_added_button_grid(control):
    from PySide6.QtWidgets import QPushButton
    window, tracker, now = control
    assert not window.findChildren(QPushButton)
    assert window.layout().count() == 2
    assert window.layout().itemAt(0).widget() is window.video
    assert window.layout().itemAt(1).widget() is window.status
    assert "b 배경" in window.windowTitle() and "m 마우스" in window.windowTitle()
    def press(key):
        window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
    press(Qt.Key.Key_B)
    press(Qt.Key.Key_S)
    assert tracker.commands == ["bg", "skin"]
    press(Qt.Key.Key_M)
    assert not window.mouse.enabled
    press(Qt.Key.Key_M)
    assert window.mouse.enabled


def test_minimizing_menu_keeps_tracking_and_desktop_mouse_control_running(control):
    window, tracker, now = control
    app = QApplication.instance()
    window.show()
    frames(window, tracker, now, LEFT, 10)
    initial = window.mouse.output_position
    window.timer.start(16)
    window.showMinimized()
    app.processEvents()
    assert window.isMinimized() and window.timer.isActive()
    assert not tracker.stop_event.is_set() and window.mouse.enabled
    for _ in range(10):
        now[0] += 0.03
        tracker.tip, tracker.tip_time, tracker.active = (0.88, 0.3), now[0], True
        tracker.interaction = (now[0], tracker.tip, LEFT)
        window.tick()
    assert window.mouse.output_position[0] > initial[0]
    anchor = window.mouse.output_position
    frames(window, tracker, now, RIGHT, 10)
    frames(window, tracker, now, LEFT_CLICK, 15)
    assert window.mouse.last_click_position == anchor
    frames(window, tracker, now, RIGHT, 10)
    frames(window, tracker, now, LEFT, 15)
    assert window.mouse.click_counts == {"left": 1, "right": 1}
    assert window.mouse.last_click_position == window.mouse.output_position == anchor
    assert window.mouse.backend.click.call_args_list[0].args == ("left",)
    assert window.mouse.backend.click.call_args_list[1].args == ("right",)
    window.timer.stop()


def test_closing_menu_stops_tracking_and_mouse_output(control, monkeypatch):
    window, tracker, now = control
    frames(window, tracker, now, LEFT, 10)
    quit_app = Mock()
    monkeypatch.setattr(QApplication, "quit", quit_app)
    window.timer.start(16)
    window.close()
    assert tracker.stop_event.is_set()
    assert window.mouse.output_position is None
    assert not window.timer.isActive()
    quit_app.assert_called_once()
