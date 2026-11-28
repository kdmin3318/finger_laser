"""실제 Windows 좌클릭. 모의 모드에서는 이 모듈을 불러오지 않는다."""
import ctypes
import sys
from ctypes import wintypes


def absolute_position(local, logical_size, client, desktop):
    """오버레이 논리 좌표 -> 가상 데스크톱 SendInput 좌표 (모니터별 배율, 음수 원점 포함)."""
    result = []
    for pos, logical, origin, pixels, start, span in zip(
            local, logical_size, client[:2], client[2:], desktop[:2], desktop[2:]):
        if not (logical > 0 and pixels > 0 and 0 < span <= 65536 and 0 <= pos <= logical):
            raise ValueError("유효하지 않은 화면 좌표 또는 크기")
        offset = origin - start + min(round(pos * pixels / logical), pixels - 1)
        if not 0 <= offset < span:
            raise ValueError("클릭 위치가 가상 데스크톱 밖에 있습니다")
        result.append(((2 * offset + 1) * 65536) // (2 * span))  # 목적 픽셀의 중심
    return tuple(result)


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class Input(ctypes.Structure):
    # INPUT 공용체의 가장 큰 멤버가 MOUSEINPUT (32/64비트 모두).
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


def left_click(hwnd, local, logical_size):
    if sys.platform != "win32":
        raise OSError("실제 클릭은 Windows 전용입니다")
    user32 = ctypes.windll.user32
    rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
    if not (user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect))
            and user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin))):
        raise ctypes.WinError()
    desktop = tuple(user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))  # X/Y/CX/CYVIRTUALSCREEN
    x, y = absolute_position(local, logical_size, (origin.x, origin.y, rect.right, rect.bottom), desktop)
    # 위치 이동과 누름/뗌을 한 번에 전송한다 (MOVE | ABSOLUTE | VIRTUALDESK, LEFTDOWN, LEFTUP).
    events = (Input * 3)(Input(0, MouseInput(x, y, 0, 0xC001)),
                         Input(0, MouseInput(0, 0, 0, 0x02)), Input(0, MouseInput(0, 0, 0, 0x04)))
    size = ctypes.sizeof(Input)
    sent = user32.SendInput(3, events, size)
    if sent == 2:  # 드물게 누름까지만 전송된 경우 버튼 해제를 시도한다. 클릭을 재시도하지 않는다.
        if not user32.SendInput(1, ctypes.byref(events[2]), size):
            raise OSError("마우스 버튼 해제 실패: 왼쪽 버튼을 직접 눌렀다 놓아 주세요")
    if sent != 3:
        raise OSError(f"Windows 입력 전송 실패 ({sent}/3)")
