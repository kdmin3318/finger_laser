import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QCursor

from hybrid.windows_mouse import WindowsMouseBackend


@pytest.fixture
def native_cursor(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows cursor backend")
    from hybrid import dpi
    screen = SimpleNamespace(name=lambda: "monitor", geometry=lambda: QRect(0, 0, 1440, 900),
                             devicePixelRatio=lambda: 2.0)
    position = [10, 20]
    def read(pointer):
        pointer._obj.x, pointer._obj.y = position
        return 1
    def move(x, y):
        position[:] = (x, y)
        return 1
    user32 = SimpleNamespace(SendInput=Mock(), GetPhysicalCursorPos=Mock(side_effect=read),
                             SetPhysicalCursorPos=Mock(side_effect=move))
    metadata = Mock(return_value=dict(native_geometry_units="physical", monitors=[
        dict(name="monitor", geometry=(0, 0, 2880, 1800))]))
    monkeypatch.setattr(dpi, "windows_dpi_state", metadata)
    qt_set = Mock()
    monkeypatch.setattr(QCursor, "setPos", qt_set)
    return WindowsMouseBackend(screen, user32), user32, position, metadata, qt_set


def test_200_percent_native_fallback_moves_cursor_when_qt_request_does_nothing(native_cursor):
    backend, user32, position, metadata, qt_set = native_cursor
    backend.move_to(720, 450)
    qt_set.assert_called_once_with(backend.screen, 720, 450)
    user32.SetPhysicalCursorPos.assert_called_once_with(1440, 900)
    assert position == [1440, 900]
    backend.move_to(720, 450)
    assert user32.SetPhysicalCursorPos.call_count == metadata.call_count == 1


def test_native_fallback_does_not_double_scale_successful_qt_movement(native_cursor):
    backend, user32, position, metadata, qt_set = native_cursor
    qt_set.side_effect = lambda screen, x, y: position.__setitem__(slice(None), (x * 2, y * 2))
    backend.move_to(720, 450)
    assert position == [1440, 900]
    user32.SetPhysicalCursorPos.assert_not_called()


def test_denied_native_cursor_move_is_reported_instead_of_silently_ignored(native_cursor):
    backend, user32, position, metadata, qt_set = native_cursor
    user32.SetPhysicalCursorPos.side_effect = None
    user32.SetPhysicalCursorPos.return_value = 0
    with pytest.raises(OSError, match="Windows 커서 이동 실패"):
        backend.move_to(720, 450)


def test_unverified_monitor_units_are_never_guessed_for_native_input(native_cursor):
    backend, user32, position, metadata, qt_set = native_cursor
    metadata.return_value["native_geometry_units"] = "possibly_virtualized"
    backend.move_to(720, 450)
    user32.SetPhysicalCursorPos.assert_not_called()


def test_failed_native_position_read_is_reported(native_cursor):
    backend, user32, position, metadata, qt_set = native_cursor
    user32.GetPhysicalCursorPos.side_effect = None
    user32.GetPhysicalCursorPos.return_value = 0
    with pytest.raises(OSError, match="Windows 커서 위치 조회 실패"):
        backend.move_to(720, 450)
