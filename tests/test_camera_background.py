from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect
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
@pytest.mark.parametrize("button", ["left", "right"])
def test_windowed_camera_cursor_and_laser_share_current_frame_coordinates(monkeypatch, tmp_path, frame_size, button):
    from apps import overlay
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    app = QApplication.instance() or QApplication([])
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 1440, 900))
    background, laser = CameraBackground(screen), LaserOverlay(screen)
    tracker = Tracker((0, 0, 1, 1), ClassicDetector)
    tracker.detector = ClassicDetector()
    tracker.want_preview = False
    backend = Mock()
    control = ControlWindow(tracker, laser, (0, 0, 1, 1), mouse_backend=backend, camera_background=background)
    control.timer.stop()
    control.show()
    app.processEvents()
    assert control.video is background and background.parentWidget() is control
    assert not background.isWindow()
    assert "c 캘리브레이션" in control.windowTitle() and "x 캘리브레이션 지우기" in control.windowTitle()
    assert control.layout().count() == 2
    now = [100.0]
    control.mouse.clock = lambda: now[0]
    w, h = frame_size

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
        vx, vy, vw, vh = background.video_geometry()
        expected = (round(vx + tip[0] * (vw - 1)), round(vy + tip[1] * (vh - 1)))
        assert control.mouse.output_position == expected
        assert (laser.pos.x(), laser.pos.y()) == expected
        backend.move_to.assert_called_with(*expected)
        assert background.frame is tracker.preview
        assert background.pointer == expected and background.pointer_visible
        assert not background.isFullScreen() and control.isVisible()
        assert not laser.isVisible()  # 전체 화면 위에 별도 투명 창을 덮지 않는다.
    for _ in range(10):
        publish((0.5, 0.5))
    control.move(42, 80)
    control.resize(700, 650)
    app.processEvents()
    publish((0.5, 0.5))
    vx, vy, vw, vh = background.video_geometry()
    assert control.mouse.output_position == (round(vx + 0.5 * (vw - 1)), round(vy + 0.5 * (vh - 1)))
    anchor = control.mouse.output_position
    for _ in range(10):
        publish((0.7, 0.7), RIGHT)
    for _ in range(10):
        publish((0.9, 0.9), LEFT_CLICK if button == "left" else LEFT)
    assert control.mouse.last_click_position == anchor
    backend.click.assert_called_once_with(button)
    control.deleteLater()
    laser.deleteLater()
    app.processEvents()


@pytest.fixture
def embedded_control(monkeypatch, tmp_path, request):
    import time
    from apps import overlay
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(overlay, "CALIB_PATH", tmp_path / "calibration.json")
    monkeypatch.setattr(overlay, "DATA", tmp_path)
    app = QApplication.instance() or QApplication([])
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 1440, 900))
    background, laser = CameraBackground(screen), LaserOverlay(screen)
    tracker = Tracker((0, 0, 1, 1), ClassicDetector)
    tracker.detector = ClassicDetector()
    initial_alignment = getattr(request, "param", True)
    window = ControlWindow(tracker, laser, (0, 0, 1, 1), mouse_backend=Mock(), camera_background=background,
                           preview_alignment=initial_alignment)
    if not initial_alignment:
        laser.show()
    window.timer.stop()
    window.show()
    app.processEvents()
    now = time.perf_counter()
    tracker.camera_ready = True
    tracker.preview = np.full((480, 640, 3), 80, np.uint8)
    tracker.tip, tracker.tip_time, tracker.active = (0.5, 0.5), now, True
    tracker.interaction = (now, tracker.tip, LEFT)
    tracker.tracking_sample = TrackingSample(*tracker.interaction, frame_size=(640, 480))
    window.mouse.clock = lambda: now
    window.tick()
    yield window, tracker, overlay.CALIB_PATH
    window.deleteLater()
    laser.deleteLater()
    app.processEvents()


def press(window, key):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    window.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))


def test_original_c_key_opens_nine_targets_and_escape_restores_fingertip_view(embedded_control):
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    saved.write_text("untouched previous calibration", encoding="utf-8")
    press(window, Qt.Key.Key_C)
    assert window.cal is not None and len(window.cal["targets"]) == 9
    assert window.overlay.calib_view is not None and window.overlay.isVisible()
    assert not window.preview_alignment and window.mouse.motion.direct
    assert window.mouse.output_position is None and window.mouse.click_anchor is None
    window.tick()
    window.mouse.backend.click.assert_not_called()
    assert window.video.isVisible()
    press(window, Qt.Key.Key_Escape)
    assert window.cal is None and window.overlay.calib_view is None
    assert window.preview_alignment and window.mouse.motion.direct
    assert not window.overlay.isVisible() and not tracker.stop_event.is_set()
    assert saved.read_text(encoding="utf-8") == "untouched previous calibration"


def test_original_calibration_save_clear_and_view_switch_preserve_mapping(embedded_control):
    import json
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_C)
    gx, gy, width, height = window.display_signature[:4]
    x0, y0, x1, y1 = window.roi
    window.cal["cam"] = [(x0 + x / width * (x1 - x0), y0 + y / height * (y1 - y0))
                         for x, y in window.cal["targets"]]
    window._finish_calibration()
    assert window.cal is None and window.homography is not None
    assert not window.preview_alignment and window.use_saved_calibration
    record = json.loads(saved.read_text(encoding="utf-8"))
    assert record["width"] == 1440 and record["height"] == 900
    assert record["screen_coordinate_space"] == "qt_logical_local"
    assert len(record["cam"]) == len(record["targets"]) == 9
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    assert window._mouse_point(center) == pytest.approx((720, 450), abs=0.01)
    previous = saved.read_bytes()
    press(window, Qt.Key.Key_F4)
    assert window.preview_alignment and window.homography is not None
    assert window._mapping_context()["homography"] is None
    press(window, Qt.Key.Key_F2)
    assert not window.preview_alignment and window.homography is not None
    assert window._mouse_point(center) == pytest.approx((720, 450), abs=0.01)
    assert saved.read_bytes() == previous
    press(window, Qt.Key.Key_X)
    assert window.homography is None and not saved.exists()


def test_preview_toggle_keeps_original_ui_and_does_not_move_to_hidden_fingertip(embedded_control):
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_P)
    assert not tracker.want_preview and window.video.isHidden()
    window.tick()
    assert window.mouse.output_position is None
    assert window.isVisible() and not tracker.stop_event.is_set()
    press(window, Qt.Key.Key_P)
    assert tracker.want_preview and not window.video.isHidden()
    window.tick()
    assert window.mouse.output_position is not None


@pytest.mark.parametrize("embedded_control", [True, False], indirect=True)
def test_separate_mode_keys_desktop_click_unlock_and_resume(embedded_control):
    import time
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    def publish(states, metrics=None, tip=(0.5, 0.5), count=10):
        for _ in range(count):
            now[0] += 0.04
            tracker.tip, tracker.tip_time, tracker.active = tip, now[0], states[0] == "extended"
            tracker.interaction = (now[0], tip, states)
            tracker.tracking_sample = TrackingSample(*tracker.interaction, metrics=metrics, frame_size=(640, 480))
            window.tick()
    press(window, Qt.Key.Key_F4)
    press(window, Qt.Key.Key_F4)
    assert window.preview_alignment and window.mouse.motion.direct
    press(window, Qt.Key.Key_F2)
    assert not window.preview_alignment and window.mouse.motion.direct
    press(window, Qt.Key.Key_F2)
    assert window.preview_alignment and window.overlay.hand_cutout is None
    press(window, Qt.Key.Key_F2)
    assert not window.preview_alignment and window.mouse.motion.direct
    publish(LEFT)
    anchor = window.mouse.output_position
    near = ("transition", "transition", "bent", "bent")
    publish(RIGHT, count=1)
    publish(near, ((140, 1.05), (139, 1.05)), tip=(0.8, 0.8))
    assert window.mouse.gesture.ready and window.mouse.output_position == anchor
    publish(LEFT_CLICK, tip=(0.9, 0.9))
    assert window.mouse.click_counts == {"left": 1, "right": 0}
    publish(near, ((140, 1.05), (139, 1.05)), tip=(0.8, 0.8))
    publish(LEFT, tip=(0.9, 0.9))
    assert window.mouse.click_counts == {"left": 1, "right": 1}
    assert window.mouse.output_position == window.mouse.last_click_position == anchor
    publish(("bent",) * 4, ((108, 1.09), (115, 1.18)))
    assert not window.mouse.gesture.holding and window.mouse.click_anchor is None
    publish(LEFT, tip=(0.85, 0.7), count=20)
    assert window.mouse.output_position != anchor and window.mouse.tracking_state == "tracking"
    publish(RIGHT)
    assert window.mouse.gesture.holding
    before = window.mouse.output_position
    press(window, Qt.Key.Key_F3)
    assert not window.mouse.gesture.holding and window.mouse.output_position == before
    publish(LEFT, tip=(0.2, 0.3), count=2)
    assert window.mouse.output_position != before
    assert window.mouse.output_position == tuple(round(v) for v in window._mouse_point((0.2, 0.3)))
    assert window.mouse.click_counts == {"left": 1, "right": 1}


@pytest.mark.parametrize("mode", ["fingertip", "desktop"])
@pytest.mark.parametrize("start_with_both", [False, True])
def test_six_requirements_share_tracking_lock_click_unlock_and_original_ui(embedded_control, mode, start_with_both):
    import time
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_F4 if mode == "fingertip" else Qt.Key.Key_F2)
    window.mouse.reset()
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    def publish(states, tip=(0.4, 0.4), metrics=None, count=10):
        for _ in range(count):
            now[0] += 0.04
            tracker.tip, tracker.tip_time, tracker.active = tip, now[0], states[0] == "extended"
            tracker.interaction = (now[0], tip, states)
            tracker.tracking_sample = TrackingSample(*tracker.interaction, metrics=metrics, frame_size=(640, 480))
            window.tick()
            position = window.mouse.output_position
            if position is not None:
                assert (window.overlay.pos.x() + window.overlay.x(),
                        window.overlay.pos.y() + window.overlay.y()) == position
    if not start_with_both:
        publish(LEFT)
    publish(RIGHT)
    anchor = window.mouse.output_position
    assert window.mouse.gesture.ready and window.mouse.click_anchor == anchor
    assert anchor == tuple(round(v) for v in window._mouse_point((0.4, 0.4)))
    publish(LEFT_CLICK, (0.8, 0.8))
    assert window.mouse.click_counts == {"left": 1, "right": 0}
    publish(RIGHT, (0.7, 0.7))
    publish(LEFT, (0.9, 0.9))
    assert window.mouse.click_counts == {"left": 1, "right": 1}
    assert window.mouse.output_position == window.mouse.last_click_position == anchor
    publish(RIGHT)
    publish(("transition", "extended", "bent", "bent"), count=3)
    publish(("bent",) * 4, metrics=((108, 1.09), (115, 1.18)))
    assert window.mouse.click_counts == {"left": 1, "right": 1}
    assert window.mouse.click_anchor is None and not window.mouse.gesture.holding
    publish(LEFT, (0.8, 0.7), count=25)
    assert window.mouse.tracking_state == "tracking" and window.mouse.output_position != anchor
    assert window.layout().count() == 2 and not window.isFullScreen()
    assert all(all(isinstance(value, int) for value in call.args)
               for call in window.mouse.backend.move_to.call_args_list)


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
    assert background.isVisible() and control.isVisible() and not background.isFullScreen()
    tracker.error = "unsupported camera mode"
    control.tick()
    assert not background.isVisible() and not laser.isVisible()
    assert control.isVisible() and "unsupported camera mode" in control.status.text()
    control.hide()
    control.deleteLater()
    background.deleteLater()
    laser.deleteLater()
    app.processEvents()


def test_mouse_defaults_keep_fingertip_alignment_in_windowed_camera():
    args = parse_args(["--detector", "hybrid", "--mouse"])
    from hybrid.coordinates import DEFAULT_MOUSE_ROI
    assert args.camera_background and tuple(args.roi) == (0, 0, 1, 1)
    assert not args.allow_roi_edges and args.ignore_calibration
    desktop = parse_args(["--detector", "hybrid", "--mouse", "--no-camera-background"])
    assert not desktop.camera_background and tuple(desktop.roi) == DEFAULT_MOUSE_ROI
    assert desktop.allow_roi_edges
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
        parse_args(["--detector", "hybrid", "--mouse", "--camera-background", *extra])


def test_camera_view_paints_hud_and_keeps_keyboard_and_close_controls(monkeypatch):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    background = CameraBackground(SimpleNamespace(geometry=lambda: QRect(0, 0, 640, 480)))
    background.resize(640, 480)
    background.set_frame(np.zeros((360, 640, 3), np.uint8))
    background.set_hud("MOVE / 검지 끝 / q: 종료")
    key_handler, closed = Mock(), Mock()
    background.key_handler, background.close_handler = key_handler, closed
    key = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Q, Qt.KeyboardModifier.NoModifier)
    background.keyPressEvent(key)
    key_handler.assert_called_once_with(key)
    background.show()
    app.processEvents()
    center_global = background.mapToGlobal(QPoint(320, 240))
    background.set_pointer((center_global.x(), center_global.y()), True)
    shot = background.grab()
    assert shot.size().width() == 640
    center = shot.toImage().pixelColor(320, 240)
    assert center.red() > 220 and center.green() > 220 and center.blue() > 220
    background.close()
    closed.assert_called_once()
    background.deleteLater()
    app.processEvents()


def test_desktop_cutout_follows_cursor_and_lock_anchor_without_covering_ui(embedded_control):
    import time
    from PySide6.QtCore import Qt
    from hybrid.hand_cutout import make_hand_cutout
    from tests.test_hand_cutout import hand_landmarks
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_F2)
    assert tracker.want_hand and window.mouse.motion.direct
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    frame = np.full((480, 640, 3), (80, 130, 190), np.uint8)
    def publish(states=LEFT, tip=(.42, .15), count=1, status="tracked", hand_age=0):
        for _ in range(count):
            now[0] += .04
            points = tuple((x + tip[0] - .42, y + tip[1] - .15, z) for x, y, z in hand_landmarks())
            tracker.hand_cutout = make_hand_cutout(frame, points, now[0] - hand_age)
            tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
            tracker.interaction = (now[0], tip, states)
            tracker.tracking_sample = TrackingSample(*tracker.interaction, status=status, frame_size=(640, 480))
            window.tick()
    def assert_aligned():
        hand = window.overlay.hand_cutout
        assert hand is tracker.hand_cutout and hand is not None
        rect = window.overlay._hand_rect()
        scale = rect.width() / hand.rgba.shape[1]
        painted_tip = (rect.x() + hand.tip[0] * scale + window.overlay.x(),
                       rect.y() + hand.tip[1] * scale + window.overlay.y())
        assert painted_tip == pytest.approx(window.mouse.output_position)
        assert window.overlay.isVisible()
    for tip in ((.3, .2), (.5, .2), (.4, .15)):
        publish(tip=tip, count=6)
        assert_aligned()
        assert window.mouse.output_position == tuple(round(v) for v in window._mouse_point(tip))
    publish(RIGHT, count=10)
    anchor = window.mouse.output_position
    publish(LEFT_CLICK, tip=(.55, .2), count=10)
    assert_aligned()
    assert window.mouse.output_position == window.mouse.last_click_position == anchor
    assert window.mouse.click_counts == {"left": 1, "right": 0}
    publish(RIGHT, count=10)
    publish(LEFT, tip=(.3, .2), count=10)
    assert_aligned()
    assert window.mouse.click_counts == {"left": 1, "right": 1}
    publish(("bent",) * 4, count=10)
    publish(LEFT, tip=(.55, .2), count=10)
    assert_aligned()
    assert window.mouse.output_position != anchor
    press(window, Qt.Key.Key_P)
    publish()
    assert_aligned()  # 숨긴 미리보기와 무관하게 바탕화면에서 계속 작동한다.
    window.showMinimized()
    QApplication.instance().processEvents()
    publish(tip=(.5, .2))
    assert window.isMinimized()
    assert_aligned()
    window.showNormal()
    QApplication.instance().processEvents()
    publish(hand_age=.1)
    assert window.overlay.hand_cutout is None  # 다른 프레임의 손 영상을 합성하지 않는다.
    publish(status="lost")
    assert window.overlay.hand_cutout is None
    press(window, Qt.Key.Key_F4)
    assert not tracker.want_hand and window.overlay.hand_cutout is None
    press(window, Qt.Key.Key_F2)
    publish()
    assert_aligned()
    press(window, Qt.Key.Key_C)
    publish()
    assert window.overlay.hand_cutout is None and window.overlay.calib_view is not None
    assert window.layout().count() == 2


@pytest.mark.parametrize("mode", ["fingertip", "desktop"])
@pytest.mark.parametrize("button", ["left", "right"])
@pytest.mark.parametrize("dropout", [False, True])
def test_first_bent_camera_frame_dispatches_click_without_extra_wait(embedded_control, mode, button, dropout):
    import time
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_F4 if mode == "fingertip" else Qt.Key.Key_F2)
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    def publish(states):
        now[0] += .04
        tracker.tip, tracker.tip_time, tracker.active = (.5, .5), now[0], states[0] == "extended"
        tracker.interaction = (now[0], tracker.tip, states)
        tracker.tracking_sample = TrackingSample(*tracker.interaction, frame_size=(640, 480))
        window.tick()
    for _ in range(10):
        publish(RIGHT)
    assert window.mouse.gesture.ready
    anchor = window.mouse.click_anchor
    if dropout:
        now[0] += .04
        tracker.interaction = (now[0], None, None)
        tracker.tracking_sample = TrackingSample(*tracker.interaction, source="held", status="coasting")
        window.tick()
        window.mouse.backend.click.assert_not_called()
        assert window.mouse.gesture.ready_recovery_until is not None
    pose = LEFT_CLICK if button == "left" else LEFT
    publish(pose)
    window.mouse.backend.click.assert_called_once_with(button)
    assert window.mouse.last_click_position == window.mouse.output_position == anchor
    assert window.mouse.gesture.phase == ("LEFT CLICK" if button == "left" else "RIGHT CLICK")
    for _ in range(20):
        publish(pose)
    window.mouse.backend.click.assert_called_once_with(button)


def test_global_f2_exit_restores_preview_and_releases_hotkey(embedded_control):
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    hotkey = Mock()
    hotkey.set_enabled.return_value = True
    hotkey.matches.return_value = True
    window.desktop_exit_hotkey = hotkey
    press(window, Qt.Key.Key_F2)
    assert not window.preview_alignment
    hotkey.set_enabled.assert_called_with(True)
    window.showMinimized()
    QApplication.instance().processEvents()
    assert window.nativeEvent(b"windows_generic_MSG", 123) == (True, 0)
    assert window.preview_alignment and not tracker.want_hand
    assert window.isVisible() and not window.isMinimized()
    assert window.overlay.hand_cutout is None and window.mouse.click_anchor is None
    hotkey.set_enabled.assert_called_with(False)
    window.desktop_exit_hotkey = None


def test_global_f4_reveals_preview_without_help_or_new_ui(embedded_control):
    window, tracker, saved = embedded_control
    hotkey = Mock()
    hotkey.matches.return_value = True
    window.preview_hotkey = hotkey
    window.showMinimized()
    QApplication.instance().processEvents()
    assert window.nativeEvent(b"windows_generic_MSG", 123) == (True, 0)
    assert window.preview_alignment and not window.isMinimized()
    assert "F4" in window.windowTitle() and "F1" not in window.windowTitle()
    assert window.layout().count() == 2
    window.preview_hotkey = None


def test_desktop_click_error_keeps_native_movement_path_active(embedded_control):
    import time
    from PySide6.QtCore import Qt
    window, tracker, saved = embedded_control
    press(window, Qt.Key.Key_F2)
    now = [time.perf_counter()]
    window.mouse.clock = lambda: now[0]
    def publish(states, tip=(.5, .5), count=10):
        for _ in range(count):
            now[0] += .04
            tracker.tip, tracker.tip_time, tracker.active = tip, now[0], True
            tracker.interaction = (now[0], tip, states)
            tracker.tracking_sample = TrackingSample(*tracker.interaction, frame_size=(640, 480))
            window.tick()
    publish(RIGHT)
    anchor = window.mouse.output_position
    window.mouse.backend.click.side_effect = OSError("click failed")
    publish(LEFT_CLICK)
    assert window.mouse.enabled and window.mouse.click_error == "click failed"
    assert "클릭 오류(이동 유지)" in window.status.text()
    publish(("bent",) * 4)
    publish(LEFT, (.8, .7))
    assert window.mouse.output_position != anchor
    window.mouse.backend.move_to.assert_called_with(*window.mouse.output_position)
