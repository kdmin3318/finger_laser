import ctypes
from ctypes import wintypes
from types import SimpleNamespace
from unittest.mock import Mock

from hybrid.windows_hotkeys import DesktopExitHotkey, PreviewHotkey


def test_desktop_exit_registers_number_1_without_repeat_and_releases_registration():
    user32 = SimpleNamespace(RegisterHotKey=Mock(return_value=1), UnregisterHotKey=Mock(return_value=1))
    hotkey = DesktopExitHotkey(123, user32)
    assert hotkey.set_enabled(True) and hotkey.set_enabled(True)
    user32.RegisterHotKey.assert_called_once_with(123, hotkey.ID, 0x4000, 0x31)
    message = wintypes.MSG()
    message.message, message.wParam = hotkey.WM_HOTKEY, hotkey.ID
    assert hotkey.matches(ctypes.addressof(message))
    message.wParam += 1
    assert not hotkey.matches(ctypes.addressof(message))
    assert hotkey.set_enabled(False) and not hotkey.active
    user32.UnregisterHotKey.assert_called_once_with(123, hotkey.ID)


def test_hotkey_collision_does_not_mark_registration_active():
    user32 = SimpleNamespace(RegisterHotKey=Mock(return_value=0), UnregisterHotKey=Mock(return_value=1))
    hotkey = DesktopExitHotkey(123, user32)
    assert not hotkey.set_enabled(True) and not hotkey.active
    assert not hotkey.matches(0)
    assert hotkey.set_enabled(False)
    user32.UnregisterHotKey.assert_not_called()


def test_preview_global_key_is_number_3_and_releases_registration():
    user32 = SimpleNamespace(RegisterHotKey=Mock(return_value=1), UnregisterHotKey=Mock(return_value=1))
    hotkey = PreviewHotkey(123, user32)
    assert hotkey.set_enabled(True)
    user32.RegisterHotKey.assert_called_once_with(123, 0x4F34, 0x4000, 0x33)
    assert hotkey.set_enabled(False)
    user32.UnregisterHotKey.assert_called_once_with(123, 0x4F34)
