"""Qt 논리 좌표와 Windows 네이티브 DPI 상태의 조회·진단. OS 배율은 변경하지 않는다."""
import ctypes
import math
import os
import sys


def configure_qt_dpi():
    """QApplication 생성 전에 소수 배율 정책을 지정한다. 명시적 환경 설정은 존중한다."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None and "QT_SCALE_FACTOR_ROUNDING_POLICY" not in os.environ:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)


def windows_dpi_state():
    if sys.platform != "win32":
        return dict(process="not_windows", thread="not_windows", monitors=[])
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    result = dict(process="unavailable", thread="unavailable", monitors=[])
    equal = getattr(user32, "AreDpiAwarenessContextsEqual", None)
    if equal is not None:
        equal.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        equal.restype = wintypes.BOOL
        def name(context):
            for value, label in ((-1, "unaware"), (-2, "system"), (-3, "per_monitor_v1"),
                                 (-4, "per_monitor_v2"), (-5, "unaware_gdi_scaled")):
                if equal(context, ctypes.c_void_p(value)):
                    return label
            return "unknown"
        thread = getattr(user32, "GetThreadDpiAwarenessContext", None)
        if thread is not None:
            thread.argtypes, thread.restype = (), ctypes.c_void_p
            result["thread"] = name(thread())
        process = getattr(user32, "GetDpiAwarenessContextForProcess", None)
        if process is not None:
            process.argtypes, process.restype = (ctypes.c_void_p,), ctypes.c_void_p
            result["process"] = name(process(None))

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]

    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    get_info = user32.GetMonitorInfoW
    get_info.argtypes, get_info.restype = (ctypes.c_void_p, ctypes.POINTER(MonitorInfo)), wintypes.BOOL
    def collect(handle, hdc, rect, data):
        info = MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        if get_info(handle, ctypes.byref(info)):
            r = info.rcMonitor
            result["monitors"].append(dict(name=info.szDevice,
                                           geometry=(r.left, r.top, r.right - r.left, r.bottom - r.top)))
        return True
    enumerate_monitors = user32.EnumDisplayMonitors
    enumerate_monitors.argtypes = (ctypes.c_void_p, ctypes.c_void_p, callback_type, wintypes.LPARAM)
    enumerate_monitors.restype = wintypes.BOOL
    enumerate_monitors(None, None, callback_type(collect), 0)
    result["native_geometry_units"] = ("physical" if result["thread"] in ("per_monitor_v1", "per_monitor_v2")
                                       else "possibly_virtualized")
    return result


def screen_signature(screen):
    r = screen.geometry()
    return (r.x(), r.y(), r.width(), r.height(), float(screen.devicePixelRatio()))


def logical_to_native(point, logical_geometry, native_geometry, dpr):
    """진단용 물리 좌표 예측값. 입력에는 사용하지 않고 QCursor에는 논리 좌표를 전달한다."""
    x, y = point
    lx, ly, width, height = logical_geometry
    nx, ny, nw, nh = native_geometry
    if not all(math.isfinite(v) for v in (*point, *logical_geometry, *native_geometry, dpr)) or dpr <= 0:
        raise ValueError("유효하지 않은 DPI/화면 좌표입니다.")
    if not (lx <= x < lx + width and ly <= y < ly + height):
        raise ValueError("논리 좌표가 선택 화면 밖입니다.")
    # Windows의 모니터 원점은 Qt에서 배율로 나누지 않는다. 화면 내부 변위에만 DPR을 적용한다.
    return (nx + math.floor((x - lx) * dpr + 0.5), ny + math.floor((y - ly) * dpr + 0.5))


def dpi_snapshot(app):
    native = windows_dpi_state()
    monitors = {m["name"]: m["geometry"] for m in native["monitors"]}
    screens = []
    for screen in app.screens():
        x, y, width, height, dpr = screen_signature(screen)
        screens.append(dict(name=screen.name(), logical_geometry=(x, y, width, height), dpr=dpr,
                            logical_dpi=screen.logicalDotsPerInch(), native_geometry=monitors.get(screen.name())))
    keys = ("QT_SCALE_FACTOR", "QT_SCREEN_SCALE_FACTORS", "QT_SCALE_FACTOR_ROUNDING_POLICY",
            "QT_ENABLE_HIGHDPI_SCALING", "QT_FONT_DPI", "QT_USE_PHYSICAL_DPI")
    return dict(windows=native, rounding_policy=app.highDpiScaleFactorRoundingPolicy().name,
                overrides={key: os.environ[key] for key in keys if key in os.environ}, screens=screens)
