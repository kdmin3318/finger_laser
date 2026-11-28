"""슬라이드 넘기기용 실제 키 입력(→ 다음, ← 이전). 모의 모드에서는 이 모듈을 불러오지 않는다.

키는 지금 포커스를 가진 창으로 간다. 발표 전에 PowerPoint/Keynote 슬라이드쇼 창을 한 번 클릭해 둔다.
"""
import ctypes
import sys

WIN_VK = {"next": 0x27, "prev": 0x25}      # VK_RIGHT, VK_LEFT
MAC_KEYCODE = {"next": 124, "prev": 123}   # kVK_RightArrow, kVK_LeftArrow


def press(direction):
    if direction not in WIN_VK:
        raise ValueError(f"알 수 없는 방향: {direction}")
    if sys.platform == "win32":
        _press_windows(WIN_VK[direction])
    elif sys.platform == "darwin":
        _press_mac(MAC_KEYCODE[direction])
    else:
        raise OSError("실제 키 입력은 Windows, macOS 전용입니다")


def _press_windows(vk):
    from ctypes import wintypes

    class KeyInput(ctypes.Structure):
        _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

    class MouseInput(ctypes.Structure):   # INPUT 공용체 크기를 맞추기 위해서만 둔다
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                    ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

    class Union(ctypes.Union):
        _fields_ = [("ki", KeyInput), ("mi", MouseInput)]

    class Input(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", Union)]

    extended, keyup = 0x0001, 0x0002     # 화살표는 확장 키
    events = (Input * 2)(Input(1, Union(ki=KeyInput(vk, 0, extended, 0, 0))),
                         Input(1, Union(ki=KeyInput(vk, 0, extended | keyup, 0, 0))))
    sent = ctypes.windll.user32.SendInput(2, events, ctypes.sizeof(Input))
    if sent != 2:
        raise OSError(f"Windows 키 입력 전송 실패 ({sent}/2)")


def _press_mac(keycode):
    services = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    services.AXIsProcessTrusted.restype = ctypes.c_bool
    if not services.AXIsProcessTrusted():
        # 권한이 없으면 macOS 가 이벤트를 조용히 버리므로 먼저 알린다
        raise OSError("손쉬운 사용 권한이 필요합니다: 시스템 설정 → 개인정보 보호 및 보안 → 손쉬운 사용에서 "
                      "터미널(또는 IDE)을 허용한 뒤 다시 실행하세요")
    services.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
    services.CGEventCreateKeyboardEvent.argtypes = (ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool)
    services.CGEventPost.argtypes = (ctypes.c_uint32, ctypes.c_void_p)
    foundation = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    foundation.CFRelease.argtypes = (ctypes.c_void_p,)
    for down in (True, False):
        event = services.CGEventCreateKeyboardEvent(None, keycode, down)
        if not event:
            raise OSError("macOS 키 이벤트를 만들지 못했습니다")
        services.CGEventPost(0, event)   # kCGHIDEventTap
        foundation.CFRelease(event)
