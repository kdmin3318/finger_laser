"""Qt의 다중 모니터 좌표와 Windows SendInput을 사용하는 선택적 마우스 백엔드."""
import ctypes
import sys


class _MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_int32), ("dy", ctypes.c_int32),
                ("mouseData", ctypes.c_uint32), ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32), ("dwExtraInfo", ctypes.c_size_t)]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_uint16), ("wScan", ctypes.c_uint16),
                ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32),
                ("dwExtraInfo", ctypes.c_size_t)]


class _HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_uint32), ("wParamL", ctypes.c_uint16),
                ("wParamH", ctypes.c_uint16)]


class _InputPayload(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ("payload",)
    _fields_ = [("type", ctypes.c_uint32), ("payload", _InputPayload)]


def click_inputs(button):
    flags = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010)}
    if button not in flags:
        raise ValueError(f"Unknown mouse button: {button}")
    events = (_Input * 2)()
    for event, flag in zip(events, flags[button]):
        event.type = 0  # INPUT_MOUSE
        event.mi.dwFlags = flag
    return events


class WindowsMouseBackend:
    def __init__(self, screen=None, user32=None):
        if sys.platform != "win32":
            raise RuntimeError("--mouse는 Windows에서 지원합니다.")
        user32 = ctypes.WinDLL("user32", use_last_error=True) if user32 is None else user32
        self.send_input = user32.SendInput
        self.send_input.argtypes = (ctypes.c_uint32, ctypes.POINTER(_Input), ctypes.c_int)
        self.send_input.restype = ctypes.c_uint32
        self.screen = screen
        from ctypes import wintypes
        self.get_physical = user32.GetPhysicalCursorPos
        self.get_physical.argtypes, self.get_physical.restype = (ctypes.POINTER(wintypes.POINT),), wintypes.BOOL
        self.set_physical = user32.SetPhysicalCursorPos
        self.set_physical.argtypes, self.set_physical.restype = (ctypes.c_int, ctypes.c_int), wintypes.BOOL
        self._mapping_signature = self._native_mapping = None

    def _physical_target(self, screen, x, y):
        from hybrid.dpi import logical_to_native, screen_signature, windows_dpi_state
        signature = (screen.name(), *screen_signature(screen))
        if signature != self._mapping_signature:
            self._mapping_signature, self._native_mapping = signature, None
            state = windows_dpi_state()
            if state.get("native_geometry_units") == "physical":
                monitor = next((m for m in state["monitors"] if m["name"] == screen.name()), None)
                if monitor is not None:
                    self._native_mapping = (signature[1:5], monitor["geometry"], signature[5])
        if self._native_mapping is None:
            return None
        logical, native, dpr = self._native_mapping
        return logical_to_native((x, y), logical, native, dpr)

    def move_to(self, x, y):
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QCursor, QGuiApplication
        # Qt 전역 논리 좌표를 사용하므로 음수 모니터 위치와 배율 변환을 Qt에 맡긴다.
        screen = self.screen or QGuiApplication.screenAt(QPoint(x, y))
        if screen is None or not screen.geometry().contains(QPoint(x, y)):
            raise ValueError("커서 좌표가 선택한 Qt 화면 밖입니다.")
        QCursor.setPos(screen, x, y)
        # Qt 요청은 반환값이 없다. 네이티브 위치가 그대로면 검증된 DPI
        # 변환으로 보완해 레이저만 움직이고 실제 커서가 남는 경우를 막는다.
        target = self._physical_target(screen, x, y)
        if target is not None:
            from ctypes import wintypes
            observed = wintypes.POINT()
            if not self.get_physical(ctypes.byref(observed)):
                raise OSError(f"Windows 커서 위치 조회 실패 (오류 {ctypes.get_last_error()})")
            if abs(observed.x - target[0]) > 1 or abs(observed.y - target[1]) > 1:
                if not self.set_physical(*target):
                    raise OSError(f"Windows 커서 이동 실패 (오류 {ctypes.get_last_error()})")

    def click(self, button):
        events = click_inputs(button)
        if self.send_input(2, events, ctypes.sizeof(_Input)) != 2:
            # 일부 이벤트만 전달됐더라도 버튼을 누른 상태로 남기지 않도록 해제를 시도한다.
            release = (_Input * 1)(events[1])
            self.send_input(1, release, ctypes.sizeof(_Input))
            raise OSError("Windows가 마우스 입력을 전달하지 못했습니다.")

    def cursor_state(self):
        from ctypes import wintypes
        from PySide6.QtGui import QCursor
        logical = QCursor.pos(self.screen) if self.screen is not None else QCursor.pos()
        point = wintypes.POINT()
        physical = None
        if ctypes.windll.user32.GetPhysicalCursorPos(ctypes.byref(point)):
            physical = (point.x, point.y)
        return dict(qt_logical=(logical.x(), logical.y()), windows_physical=physical)
