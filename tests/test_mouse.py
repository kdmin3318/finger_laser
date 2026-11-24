import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QRect

from apps.overlay import ControlWindow
from hybrid.mouse import MouseController
from hybrid.windows_mouse import WindowsMouseBackend, _Input, click_inputs
from tests.test_gestures import BENT, LEFT, RIGHT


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


@pytest.mark.parametrize("pose,button", [(LEFT, "left"), (RIGHT, "right")])
def test_cursor_freezes_during_flexion_and_clicks_once(pose, button):
    controller, backend, now = setup_controller()
    feed(controller, now, pose, 0, 10)
    assert backend.move_to.call_count == 1
    backend.move_to.assert_called_with(500, 400)
    feed(controller, now, BENT if button == "left" else LEFT, 0.3, 30, tip=(0.5, 0.7))
    assert all(call.args == (500, 400) for call in backend.move_to.call_args_list)
    backend.click.assert_called_once_with(button)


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


@pytest.mark.parametrize("pause", ["disabled", "calibration", "hand_loss"])
def test_pause_clears_pending_click(pause):
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    if pause == "disabled":
        controller.set_enabled(False)
        controller.update((0.3, (0.5, 0.5), LEFT))
        controller.set_enabled(True)
    elif pause == "calibration":
        controller.update((0.3, (0.5, 0.5), LEFT), allowed=False)
    else:
        controller.update((0.3, None, None))
    feed(controller, now, BENT, 0.33, 20)
    backend.click.assert_not_called()


@pytest.mark.parametrize("operation", ["move_to", "click"])
def test_os_failure_pauses_mouse_without_crashing_tracking(operation):
    controller, backend, now = setup_controller()
    getattr(backend, operation).side_effect = OSError("input denied")
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, BENT, 0.3, 20)
    assert not controller.enabled
    assert controller.error == "input denied"
    assert controller.position is None


def test_global_coordinates_include_negative_monitor_origin_and_clamp_edge():
    control = SimpleNamespace(overlay=SimpleNamespace(geometry=lambda: QRect(-1920, 100, 1920, 1080)),
                              roi=(0, 0, 1, 1), homography=None)
    assert ControlWindow._mouse_point(control, (0, 0)) == (-1920, 100)
    assert ControlWindow._mouse_point(control, (1, 1)) == (-1, 1179)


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
