from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QCursor, QGuiApplication

from hybrid.coordinates import map_mouse_point, valid_calibration
from hybrid.dpi import configure_qt_dpi, logical_to_native
from hybrid.windows_mouse import WindowsMouseBackend, click_inputs


@pytest.mark.parametrize("dpr,logical_size,center,native_last", [
    (1.0, (2880, 1800), (1440, 900), (2879, 1799)),
    (1.25, (2304, 1440), (1152, 720), (2879, 1799)),
    (1.5, (1920, 1200), (960, 600), (2879, 1799)),
    (2.0, (1440, 900), (720, 450), (2878, 1798)),
])
def test_normalized_to_qt_to_native_at_supported_scales(monkeypatch, dpr, logical_size, center, native_last):
    width, height = logical_size
    geometry, native = (0, 0, width, height), (0, 0, 2880, 1800)
    screen = SimpleNamespace(geometry=lambda: QRect(*geometry), devicePixelRatio=lambda: dpr)
    backend = WindowsMouseBackend.__new__(WindowsMouseBackend)
    backend.screen = screen
    backend._physical_target = Mock(return_value=None)
    setter = Mock()
    monkeypatch.setattr(QCursor, "setPos", setter)
    middle = map_mouse_point((0.5, 0.5), (0, 0, 1, 1), geometry)
    logical = tuple(round(v) for v in middle.screen)
    assert logical == center
    backend.move_to(*logical)
    setter.assert_called_once_with(screen, *center)  # DPR을 곱한 물리 좌표를 Qt에 넣으면 실패한다.
    assert logical_to_native(logical, geometry, native, dpr) == (1440, 900)
    edge = map_mouse_point((1, 1), (0, 0, 1, 1), geometry)
    assert logical_to_native(edge.screen, geometry, native, dpr) == native_last


@pytest.mark.parametrize("logical,native,dpr,point,expected", [
    ((-2880, 0, 1440, 900), (-2880, 0, 2880, 1800), 2, (-2160, 450), (-1440, 900)),
    ((2560, 0, 1536, 864), (2560, 0, 1920, 1080), 1.25, (3328, 432), (3520, 540)),
])
def test_mixed_dpi_monitor_origin_is_not_multiplied(logical, native, dpr, point, expected):
    assert logical_to_native(point, logical, native, dpr) == expected


def test_gap_between_qt_screens_is_rejected_before_native_cursor_call(monkeypatch):
    backend = WindowsMouseBackend.__new__(WindowsMouseBackend)
    backend.screen = SimpleNamespace(geometry=lambda: QRect(-2880, 0, 1440, 900))
    setter = Mock()
    monkeypatch.setattr(QCursor, "setPos", setter)
    with pytest.raises(ValueError):
        backend.move_to(-700, 450)
    setter.assert_not_called()


@pytest.mark.parametrize("button", ["left", "right"])
def test_native_click_does_not_contain_move_or_absolute_physical_coordinates(button):
    for event in click_inputs(button):
        assert event.mi.dx == event.mi.dy == 0
        assert not event.mi.dwFlags & (0x0001 | 0x8000 | 0x4000)  # MOVE / ABSOLUTE / VIRTUALDESK


def test_fractional_policy_is_configured_before_application_only(monkeypatch):
    monkeypatch.delenv("QT_SCALE_FACTOR_ROUNDING_POLICY", raising=False)
    monkeypatch.setattr(QGuiApplication, "instance", lambda: None)
    setter = Mock()
    monkeypatch.setattr(QGuiApplication, "setHighDpiScaleFactorRoundingPolicy", setter)
    configure_qt_dpi()
    setter.assert_called_once_with(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    setter.reset_mock()
    monkeypatch.setattr(QGuiApplication, "instance", lambda: object())
    configure_qt_dpi()
    setter.assert_not_called()


def test_explicit_rounding_environment_override_is_preserved(monkeypatch):
    monkeypatch.setenv("QT_SCALE_FACTOR_ROUNDING_POLICY", "Round")
    monkeypatch.setattr(QGuiApplication, "instance", lambda: None)
    setter = Mock()
    monkeypatch.setattr(QGuiApplication, "setHighDpiScaleFactorRoundingPolicy", setter)
    configure_qt_dpi()
    setter.assert_not_called()


def test_physical_pixel_calibration_cannot_be_loaded_as_logical_pixel_calibration():
    camera = [[x, y] for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
    h = np.array([[2880, 0, 0], [0, 1800, 0], [0, 0, 1]])
    # 기록된 width/height가 논리 크기인데 targets/H는 물리 픽셀인 혼용 사례다.
    data = dict(H=h.tolist(), cam=camera, targets=[[x * 2880, y * 1800] for x, y in camera])
    assert not valid_calibration(data, 1440, 900)
