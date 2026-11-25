import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QRect

from apps.overlay import ControlWindow
from hybrid.mouse import MouseController
from hybrid.tracking import TrackingSample
from hybrid.windows_mouse import WindowsMouseBackend, _Input, click_inputs
from tests.test_gestures import BENT, LEFT, RIGHT, LEFT_CLICK


def setup_controller():
    now = [0.0]
    backend = Mock()
    controller = MouseController(backend, lambda tip: (tip[0] * 1000, tip[1] * 800),
                                 clock=lambda: now[0])
    return controller, backend, now


def feed(controller, now, states, start, count, tip=(0.5, 0.5)):
    for i in range(count):
        now[0] = start + i * 0.03
        controller.update((now[0], tip, states))


def lock_controller(controller, now):
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, RIGHT, 0.3, 10, tip=(0.7, 0.7))
    assert controller.gesture.holding and controller.gesture.ready
    assert controller.click_anchor == (500, 400)


def test_unlock_confirmation_instructs_holding_fold_instead_of_rearming():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    now[0] = 0.6
    controller.update((now[0], (0.8, 0.8), BENT))
    assert controller.gesture.phase == "UNLOCK" and controller.gesture.holding
    assert "접은 채" in controller.instruction and "펴서 클릭 준비" not in controller.instruction
    feed(controller, now, BENT, 0.63, 12)
    assert not controller.gesture.holding and "이동 재개" in controller.instruction
    backend.click.assert_not_called()


@pytest.mark.parametrize("pose,button", [(LEFT_CLICK, "left"), (LEFT, "right")])
def test_locked_click_uses_anchor_even_if_os_cursor_was_moved(pose, button):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    os_position, clicked_at = [None], []
    backend.move_to.side_effect = lambda x, y: os_position.__setitem__(0, (x, y))
    backend.click.side_effect = lambda b: clicked_at.append((b, os_position[0]))
    os_position[0] = (100, 900)
    feed(controller, now, pose, 0.6, 30, tip=(0.9, 0.9))
    assert clicked_at == [(button, (500, 400))]
    assert controller.output_position == controller.last_click_position == (500, 400)
    assert controller.gesture.holding


def test_bending_index_in_move_never_clicks():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, BENT, 0.3, 30, tip=(0.5, 0.9))
    backend.click.assert_not_called()
    assert controller.output_position == (500, 400)


def test_duplicate_ui_ticks_do_not_repeat_movement():
    controller, backend, now = setup_controller()
    for _ in range(100):
        controller.update((now[0], (0.5, 0.5), LEFT))
    backend.move_to.assert_called_once()
    backend.click.assert_not_called()


@pytest.mark.parametrize("sample", [(0, (0.5, 0.5), LEFT),
                                    (2, (0.5, 0.5), LEFT),
                                    (1, None, LEFT),
                                    (1, (0.5, 0.5), None),
                                    (1, (float("nan"), 0.5), LEFT)])
def test_stale_future_missing_and_invalid_samples_do_not_move_or_click(sample):
    controller, backend, now = setup_controller()
    now[0] = 1
    controller.update(sample)
    backend.move_to.assert_not_called()
    backend.click.assert_not_called()


@pytest.mark.parametrize("pause", ["disabled", "calibration"])
def test_pause_clears_lock_and_pending_click(pause):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    feed(controller, now, ("transition", "extended", "bent", "bent"), 0.6, 3)
    now[0] = 0.69
    if pause == "disabled":
        controller.set_enabled(False)
        controller.update((0.69, (0.8, 0.8), LEFT_CLICK))
        controller.set_enabled(True)
    else:
        controller.update((0.69, (0.8, 0.8), LEFT_CLICK), allowed=False)
    feed(controller, now, LEFT_CLICK, 0.72, 20)
    backend.click.assert_not_called()
    assert controller.click_anchor is None


@pytest.mark.parametrize("operation", ["move_to", "click"])
def test_os_failures_handle_click_and_movement_separately(operation):
    controller, backend, now = setup_controller()
    if operation == "move_to":
        backend.move_to.side_effect = OSError("input denied")
    lock_controller(controller, now) if operation == "click" else feed(controller, now, LEFT, 0, 10)
    if operation == "click":
        backend.click.side_effect = OSError("input denied")
        feed(controller, now, LEFT_CLICK, 0.6, 20)
    if operation == "click":
        assert controller.enabled and controller.click_error == "input denied"
        assert controller.error is None and controller.position == (500, 400)
        feed(controller, now, BENT, 1.2, 10)
        feed(controller, now, LEFT, 1.5, 20, tip=(.9, .8))
        assert controller.tracking_state == "tracking" and controller.output_position != (500, 400)
    else:
        assert not controller.enabled
        assert controller.error == "input denied"
        assert controller.position is None


def test_click_failure_keeps_movement_enabled_and_can_retry_after_rearming():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    backend.click.side_effect = [OSError("first click denied"), None]
    feed(controller, now, LEFT_CLICK, .6, 10)
    assert controller.enabled and controller.click_error == "first click denied"
    assert controller.click_counts == {"left": 0, "right": 0}
    feed(controller, now, RIGHT, .9, 10)
    feed(controller, now, LEFT_CLICK, 1.2, 10)
    assert controller.enabled and controller.error is None and controller.click_error is None
    assert controller.click_counts == {"left": 1, "right": 0}
    assert backend.click.call_count == 2


@pytest.mark.parametrize("status,source", [("lost", "none"), ("coasting", "held"), ("fallback", "classic")])
def test_locked_missing_detection_preserves_anchor_but_requires_rearm(status, source):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    feed(controller, now, ("transition", "extended", "bent", "bent"), 0.6, 3)
    for i in range(15):
        now[0] = 0.69 + i * 0.03
        controller.update(TrackingSample(now[0], (0.9, 0.9), BENT, source, status))
    assert controller.output_position == controller.click_anchor == (500, 400)
    assert controller.gesture.holding
    feed(controller, now, LEFT_CLICK, 1.2, 20, tip=(0.9, 0.9))
    backend.click.assert_not_called()
    feed(controller, now, RIGHT, 1.8, 10)
    feed(controller, now, LEFT_CLICK, 2.1, 20)
    backend.click.assert_called_once_with("left")


@pytest.mark.parametrize("button", ["left", "right"])
@pytest.mark.parametrize("status,source", [("lost", "none"), ("coasting", "held"), ("fallback", "classic")])
@pytest.mark.parametrize("gap", [.06, .20, .30])
def test_unused_click_ready_survives_only_short_actual_detection_gaps(button, status, source, gap):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    last_valid = controller.gesture.last_time
    now[0] = last_valid + .03
    controller.update(TrackingSample(now[0], None, None, source, status))
    backend.click.assert_not_called()
    assert controller.click_anchor == (500, 400)
    now[0] = last_valid + gap
    pose = LEFT_CLICK if button == "left" else LEFT
    controller.update((now[0], (.9, .9), pose))
    if gap <= controller.gesture.max_gap:
        backend.click.assert_called_once_with(button)  # 첫 유효 bent에서 바로 클릭
        assert controller.last_click_position == (500, 400)
        now[0] += .03
        controller.update((now[0], (.8, .8), pose))
        backend.click.assert_called_once_with(button)
    else:
        backend.click.assert_not_called()
        assert not controller.gesture.ready


@pytest.mark.parametrize("button", ["left", "right"])
def test_short_dropout_does_not_rearm_an_already_consumed_click(button):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    pose = LEFT_CLICK if button == "left" else LEFT
    now[0] = .6
    controller.update((.6, (.8, .8), pose))
    backend.click.assert_called_once_with(button)
    now[0] = .63
    controller.update(TrackingSample(.63, None, None, "held", "coasting"))
    now[0] = .66
    controller.update((.66, (.9, .9), pose))
    backend.click.assert_called_once_with(button)


def test_lock_bypasses_mapper_and_filter_even_for_outside_roi_or_corrupted_target():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    controller.map_point = Mock(side_effect=AssertionError("mapping during lock"))
    controller.motion.render = Mock(side_effect=AssertionError("filter during lock"))
    controller.motion.aim = Mock(side_effect=AssertionError("aim during lock"))
    controller.motion.target = (900, 900)
    feed(controller, now, LEFT_CLICK, 0.6, 20, tip=(0.99, 0.99))
    assert controller.output_position == controller.click_anchor == (500, 400)
    backend.click.assert_called_once_with("left")


def test_global_coordinates_include_negative_monitor_origin_and_clamp_edge():
    control = SimpleNamespace(overlay=SimpleNamespace(geometry=lambda: QRect(-1920, 100, 1920, 1080)),
                              roi=(0, 0, 1, 1), homography=None)
    assert ControlWindow._mouse_point(control, (0, 0)) == (-1920, 100)
    assert ControlWindow._mouse_point(control, (1, 1)) == (-1, 1179)


def test_frame_gap_cancels_unconfirmed_lock_without_leaving_an_anchor():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, RIGHT, 0.3, 1)
    assert controller.click_anchor == (500, 400)
    feed(controller, now, RIGHT, 0.6, 10)
    assert not controller.gesture.holding and controller.click_anchor is None
    feed(controller, now, LEFT_CLICK, 0.9, 10)
    backend.click.assert_not_called()


def test_middle_fold_with_brief_false_index_fold_does_not_unlock_or_move_pointer():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    # 중지를 접는 동안 검지도 잠깐 접힌 것으로 오인되는 150ms 관측.
    feed(controller, now, BENT, 0.6, 6, tip=(0.8, 0.8))
    feed(controller, now, LEFT, 0.78, 8, tip=(0.9, 0.9))
    assert controller.gesture.holding
    assert controller.output_position == controller.click_anchor == (500, 400)
    backend.click.assert_not_called()


@pytest.mark.parametrize("interruption", ["early_fold", "missing"])
def test_cancelled_lock_entry_does_not_immediately_follow_middle_fold(interruption):
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, RIGHT, 0.3, 1)
    if interruption == "missing":
        now[0] = 0.33
        controller.update((0.33, None, None))
    timestamp = 0.36 if interruption == "missing" else 0.33
    feed(controller, now, LEFT, timestamp, 1, tip=(0.9, 0.9))
    now[0] = timestamp + 0.015
    controller.update((timestamp, (0.9, 0.9), LEFT))
    assert controller.output_position == (500, 400)
    backend.click.assert_not_called()


def test_locked_os_cursor_is_kept_at_anchor_before_right_click_dispatch():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    os_position = [(503, 402)]
    backend.move_to.side_effect = lambda x, y: os_position.__setitem__(0, (x, y))
    feed(controller, now, LEFT, 0.6, 1, tip=(0.9, 0.9))
    assert os_position[0] == (500, 400)
    backend.click.assert_called_once_with("right")
    os_position[0] = (502, 403)
    now[0] = 0.615
    controller.update((0.6, (0.9, 0.9), LEFT))
    assert os_position[0] == (500, 400)
    backend.click.assert_called_once_with("right")


def test_middle_raise_after_cursor_motion_still_locks_and_bent_index_clicks():
    controller, backend, now = setup_controller()
    for i in range(10):
        feed(controller, now, LEFT, i * 0.03, 1, tip=(0.5 + i * 0.012, 0.5))
    before_raise = controller.output_position
    assert controller.history.anchor(0.3) is None  # 이전 12px 안정성 게이트를 통과하지 못하는 이동.
    feed(controller, now, ("extended", "transition", "bent", "bent"), 0.3, 1, tip=(0.9, 0.9))
    assert controller.output_position == before_raise
    feed(controller, now, RIGHT, 0.33, 10, tip=(0.9, 0.9))
    assert controller.gesture.holding and controller.gesture.ready
    feed(controller, now, LEFT_CLICK, 0.63, 15, tip=(0.8, 0.8))
    backend.click.assert_called_once_with("left")
    assert controller.last_click_position == before_raise


def test_lock_entry_does_not_require_three_prior_move_frames_at_low_camera_fps():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 1)
    feed(controller, now, LEFT, 0.15, 1)
    for t in (0.3, 0.45, 0.6):
        now[0] = t
        controller.update((t, (0.8, 0.8), RIGHT))
    assert controller.gesture.ready and controller.click_anchor == (500, 400)
    for t in (0.75, 0.9, 1.05):
        now[0] = t
        controller.update((t, (0.9, 0.9), LEFT_CLICK))
    backend.click.assert_called_once_with("left")


@pytest.mark.parametrize("button,flags", [("left", (2, 4)), ("right", (8, 16))])
def test_native_click_uses_down_up_events_and_pointer_sized_struct(button, flags):
    events = click_inputs(button)
    assert tuple(event.mi.dwFlags for event in events) == flags
    assert all(event.type == 0 for event in events)
    assert ctypes.sizeof(_Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native backend")
@pytest.mark.parametrize("sent", [0, 1, 2])
def test_native_backend_handles_partial_input_without_real_clicks(sent):
    backend = WindowsMouseBackend()
    backend.send_input = Mock(side_effect=[sent, 1])
    if sent == 2:
        backend.click("right")
        backend.send_input.assert_called_once()
    else:
        with pytest.raises(OSError):
            backend.click("right")
        assert backend.send_input.call_count == 2
        assert backend.send_input.call_args.args[1][0].mi.dwFlags == 16
