from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QRect

from apps.common import POINT_ROI
from apps.overlay import ControlWindow, map_to_screen
from hybrid.coordinates import DEFAULT_MOUSE_ROI, map_mouse_point, valid_calibration
from tests.test_gestures import LEFT
from tests.test_mouse import feed, setup_controller


def test_reproduces_legacy_corner_clamp_and_rejects_same_camera_coordinate():
    legacy = map_to_screen((0.97, 0.7), POINT_ROI, 1440, 900)
    assert (legacy.x(), legacy.y()) == (1440, 900)
    result = map_mouse_point((0.97, 0.7), POINT_ROI, (0, 0, 1440, 900))
    assert not result.valid and result.reason == "outside_roi"
    assert result.screen is None


@pytest.mark.parametrize("tip", [(1280, 720), (-0.1, 0.5), (0.5, float("nan"))])
def test_pixel_and_invalid_normalized_coordinates_are_never_clamped(tip):
    assert not map_mouse_point(tip, (0, 0, 1, 1), (0, 0, 1440, 900)).valid


def test_singular_homography_and_projection_horizon_are_rejected():
    assert not map_mouse_point((0.5, 0.5), POINT_ROI, (0, 0, 1440, 900), np.zeros((3, 3))).valid
    h = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -0.5]])
    assert map_mouse_point((0.5, 0.5), POINT_ROI, (0, 0, 1440, 900), h).reason == "homography_horizon"


def test_finite_but_bad_calibration_does_not_force_cursor_to_corner():
    h = np.array([[1440, 0, 3000], [0, 900, 2000], [0, 0, 1]])
    result = map_mouse_point((0.8, 0.3), POINT_ROI, (0, 0, 1440, 900), h)
    assert result.reason == "outside_calibrated_screen" and result.screen is None


def test_rejected_mapping_preserves_position_and_valid_return_resumes():
    controller, backend, now = setup_controller()
    controller.map_point = lambda tip: map_mouse_point(tip, POINT_ROI, (0, 0, 1440, 900)).screen
    feed(controller, now, LEFT, 0, 10, tip=(0.8, 0.3))
    anchor = controller.output_position
    feed(controller, now, LEFT, 0.3, 10, tip=(0.97, 0.7))
    assert controller.output_position == anchor
    assert controller.tracking_state == "mapping_rejected" and controller.enabled
    backend.click.assert_not_called()
    feed(controller, now, LEFT, 0.6, 20, tip=(0.85, 0.3))
    assert controller.output_position[0] > anchor[0]


def test_negative_monitor_coordinates_remain_logical_without_dpi_multiplication():
    control = SimpleNamespace(overlay=SimpleNamespace(geometry=lambda: QRect(-1440, 100, 1440, 900)),
                              roi=(0, 0, 1, 1), homography=None)
    assert ControlWindow._mouse_point(control, (0.5, 0.5)) == (-720.5, 549.5)


def test_calibration_validation_recomputes_error_and_rejects_mismatched_units():
    camera = [[x, y] for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
    data = dict(H=[[1440, 0, 0], [0, 900, 0], [0, 0, 1]], cam=camera,
                targets=[[x * 1440, y * 900] for x, y in camera], mean_err_px=0)
    assert valid_calibration(data, 1440, 900)
    data["H"] = np.eye(3).tolist()
    assert not valid_calibration(data, 1440, 900)


def test_native_backend_passes_explicit_screen_and_logical_coordinates(monkeypatch):
    from PySide6.QtGui import QCursor
    from hybrid.windows_mouse import WindowsMouseBackend
    backend = WindowsMouseBackend.__new__(WindowsMouseBackend)
    backend.screen = SimpleNamespace(geometry=lambda: QRect(-1440, 0, 1440, 900), devicePixelRatio=lambda: 2.0)
    backend._physical_target = Mock(return_value=None)
    setter = Mock()
    monkeypatch.setattr(QCursor, "setPos", setter)
    backend.move_to(-720, 450)
    setter.assert_called_once_with(backend.screen, -720, 450)


def test_calibration_from_changed_camera_aspect_is_rejected():
    h = [[1440, 0, 0], [0, 900, 0], [0, 0, 1]]
    result = map_mouse_point((0.5, 0.5), POINT_ROI, (0, 0, 1440, 900), h,
                             camera_size=(640, 480), calibration_camera_size=(1280, 720))
    assert result.reason == "calibration_camera_aspect_changed"
    assert result.screen is None


def test_default_workspace_reaches_bottom_right_with_hand_room_in_camera():
    result = map_mouse_point((0.92, 0.75), DEFAULT_MOUSE_ROI, (0, 0, 1440, 900), allow_roi_edges=True)
    assert result.valid and result.screen == (1439, 899)
    beyond = map_mouse_point((0.97, 0.80), DEFAULT_MOUSE_ROI, (0, 0, 1440, 900), allow_roi_edges=True)
    assert beyond.valid and beyond.reason == "roi_edge" and beyond.screen == (1439, 899)
    assert not map_mouse_point((0.97, 0.80), DEFAULT_MOUSE_ROI, (0, 0, 1440, 900)).valid


@pytest.mark.parametrize("tip", [(1.1, 0.7), (0.9, -0.01), (float("nan"), 0.8)])
def test_workspace_edge_mapping_never_accepts_invalid_camera_coordinates(tip):
    assert not map_mouse_point(tip, DEFAULT_MOUSE_ROI, (0, 0, 1440, 900), allow_roi_edges=True).valid
