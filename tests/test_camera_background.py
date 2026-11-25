from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from apps.camera_background import CameraBackground, camera_viewport
from apps.overlay import ControlWindow, LaserOverlay, Tracker, parse_args
from hybrid.tracking import TrackingSample
from pointer.detector import ClassicDetector
from tests.test_gestures import LEFT, RIGHT, LEFT_CLICK


@pytest.mark.parametrize("geometry,frame_size,expected", [
    ((0, 0, 1440, 900), (960, 540), (0, 45, 1440, 810)),
    ((0, 0, 1440, 900), (640, 480), (120, 0, 1200, 900)),
    ((-1440, 100, 1440, 900), (1280, 720), (-1440, 145, 1440, 810)),
])
def test_display_viewport_preserves_aspect_and_monitor_origin(geometry, frame_size, expected):
    assert camera_viewport(geometry, frame_size) == expected


@pytest.mark.parametrize("frame_size", [(960, 540), (640, 480)])
def test_fullscreen_camera_cursor_and_laser_share_current_frame_coordinates(monkeypatch, tmp_path, frame_size):
    from apps import overlay
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    app = QApplication.instance() or QApplication([])
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 1440, 900))
    background, laser = CameraBackground(screen), LaserOverlay(screen)
    monkeypatch.setattr(background, "showFullScreen", background.show)
    tracker = Tracker((0, 0, 1, 1), ClassicDetector)
    tracker.detector = ClassicDetector()
    tracker.want_preview = False
    backend = Mock()
    control = ControlWindow(tracker, laser, (0, 0, 1, 1), mouse_backend=backend, camera_background=background)
    control.timer.stop()
    now = [100.0]
    control.mouse.clock = lambda: now[0]
    w, h = frame_size
    vx, vy, vw, vh = camera_viewport((0, 0, 1440, 900), frame_size)

    def publish(tip, states=LEFT):
        now[0] += 0.04
        tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
        tracker.preview = np.full((h, w, 3), 80, np.uint8)
        tracker.camera_ready = True
        tracker.interaction = (now[0], tip, states)
        tracker.tracking_sample = TrackingSample(*tracker.interaction, source="fused",
            raw_mediapipe=tip, frame_size=frame_size)
        control.tick()

    for tip in ((0.1, 0.1), (0.25, 0.8), (0.5, 0.5), (0.85, 0.9), (1.0, 1.0)):
        publish(tip)
        expected = (round(vx + tip[0] * (vw - 1)), round(vy + tip[1] * (vh - 1)))
        assert control.mouse.output_position == expected
        assert (laser.pos.x(), laser.pos.y()) == expected
        backend.move_to.assert_called_with(*expected)
        assert background.frame is tracker.preview
        assert background.pointer == expected and background.pointer_visible
        assert not laser.isVisible()  # 전체 화면 위에 별도 투명 창을 덮지 않는다.
    for _ in range(10):
        publish((0.5, 0.5))
    anchor = control.mouse.output_position
    for _ in range(10):
        publish((0.7, 0.7), RIGHT)
    for _ in range(10):
        publish((0.9, 0.9), LEFT_CLICK)
    assert control.mouse.last_click_position == anchor
    backend.click.assert_called_once_with("left")
    control.deleteLater()
    background.deleteLater()
    laser.deleteLater()
    app.processEvents()


def test_camera_startup_and_failure_never_cover_desktop_with_empty_fullscreen(monkeypatch, tmp_path):
    from apps import overlay
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    app = QApplication.instance() or QApplication([])
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 640, 480))
    background, laser = CameraBackground(screen), LaserOverlay(screen)
    tracker = Tracker((0, 0, 1, 1), ClassicDetector)
    tracker.want_background, tracker.want_preview = True, False
    tracker.detector = ClassicDetector()
    control = ControlWindow(tracker, laser, (0, 0, 1, 1), mouse_backend=Mock(), camera_background=background)
    control.timer.stop()
    control.tick()
    assert not background.isVisible() and not laser.isVisible()
    assert control.isVisible() and "준비" in control.status.text()
    tracker.preview = np.zeros((48, 64, 3), np.uint8)
    control.tick()
    assert not background.isVisible() and "검게" in control.status.text()
    tracker.preview = np.full((48, 64, 3), 80, np.uint8)
    tracker.camera_ready = True
    control.tick()
    assert background.isVisible() and not control.isVisible()
    tracker.error = "unsupported camera mode"
    control.tick()
    assert not background.isVisible() and not laser.isVisible()
    assert control.isVisible() and "unsupported camera mode" in control.status.text()
    control.hide()
    control.deleteLater()
    background.deleteLater()
    laser.deleteLater()
    app.processEvents()


def test_mouse_defaults_request_30fps_and_fullscreen_camera_without_roi_warp():
    args = parse_args(["--detector", "hybrid", "--mouse"])
    assert args.camera_background and tuple(args.roi) == (0, 0, 1, 1)
    assert not args.allow_roi_edges and args.ignore_calibration
    assert (args.camera_width, args.camera_height, args.camera_fps, args.opencv_threads) == (960, 540, 30, 1)
    classic = parse_args([])
    assert not classic.camera_configured and not classic.camera_background
    compatible = parse_args(["--detector", "hybrid", "--mouse", "--camera-width", "640",
                             "--camera-height", "480", "--no-camera-mjpeg"])
    assert not compatible.camera_mjpeg
    assert (compatible.camera_width, compatible.camera_height, compatible.camera_fps) == (640, 480, 30)


@pytest.mark.parametrize("extra", [["--camera-fps", "0"], ["--camera-width", "-1"],
    ["--camera-fps", "nan"], ["--use-calibration"], ["--roi", "0.1", "0.1", "0.9", "0.9"]])
def test_invalid_camera_or_conflicting_mapping_arguments_are_rejected(extra):
    with pytest.raises(SystemExit):
        parse_args(["--detector", "hybrid", "--mouse", *extra])


def test_camera_view_paints_hud_and_keeps_keyboard_and_close_controls(monkeypatch):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    background = CameraBackground(SimpleNamespace(geometry=lambda: QRect(0, 0, 640, 480)))
    background.set_frame(np.zeros((360, 640, 3), np.uint8))
    background.set_hud("MOVE / 검지 끝 / q: 종료")
    background.set_pointer((320, 240), True)
    key_handler, closed = Mock(), Mock()
    background.key_handler, background.close_handler = key_handler, closed
    key = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Q, Qt.KeyboardModifier.NoModifier)
    background.keyPressEvent(key)
    key_handler.assert_called_once_with(key)
    background.show()
    app.processEvents()
    shot = background.grab()
    assert shot.size().width() == 640
    center = shot.toImage().pixelColor(320, 240)
    assert center.red() > 220 and center.green() > 220 and center.blue() > 220
    background.close()
    closed.assert_called_once()
    background.deleteLater()
    app.processEvents()
