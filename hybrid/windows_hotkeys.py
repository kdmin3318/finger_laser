"""숫자 1 바탕화면 해제, 숫자 3 손끝 일치 Windows 단축키. 종료 시 등록 해제."""
import ctypes
from ctypes import wintypes


class DesktopExitHotkey:
    ID = 0x4F32
    KEY = 0x31  # 숫자열 1
    WM_HOTKEY = 0x0312

    def __init__(self, hwnd, user32=None):
        self.hwnd, self.active = int(hwnd), False
        user32 = ctypes.WinDLL("user32", use_last_error=True) if user32 is None else user32
        self.register, self.unregister = user32.RegisterHotKey, user32.UnregisterHotKey
        self.register.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
        self.register.restype = wintypes.BOOL
        self.unregister.argtypes = (wintypes.HWND, ctypes.c_int)
        self.unregister.restype = wintypes.BOOL

    def set_enabled(self, enabled):
        if enabled == self.active:
            return True
        if enabled:
            self.active = bool(self.register(self.hwnd, self.ID, 0x4000, self.KEY))  # MOD_NOREPEAT
            return self.active
        success = bool(self.unregister(self.hwnd, self.ID))
        if success:
            self.active = False
        return success

    def matches(self, address):
        if not self.active:
            return False
        message = wintypes.MSG.from_address(int(address))
        return message.message == self.WM_HOTKEY and message.wParam == self.ID


class PreviewHotkey(DesktopExitHotkey):
    ID = 0x4F34
    KEY = 0x33  # 숫자열 3
