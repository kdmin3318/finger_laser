"""트레이 앱용 Windows 기능: apps.macos 와 같은 이름의 함수를 Windows 방식으로 제공한다.

카메라 권한(개인 정보 설정 읽기), 설정 열기, 로그인 시 자동 실행(HKCU Run 레지스트리), 전역 단축키(RegisterHotKey),
오버레이 맨 위 유지(HWND_TOPMOST), 탐색기에서 파일 표시. 추가 패키지 없이 ctypes/winreg 만 쓰고,
Windows 가 아니면 모두 조용히 아무것도 안 한다.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

IS_WIN = sys.platform == "win32"
IS_MAC = False
APP_ID = "FingerLaser"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
WEBCAM_KEY = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"

# apps.macos 와 같은 번호(0 미정, 1 제한, 2 거부, 3 허용)를 쓴다. Windows 에서는 2(꺼짐)와 3(켜짐)만 나온다
CAMERA_STATUS = {0: "아직 묻지 않음", 1: "제한됨", 2: "꺼짐", 3: "허용됨"}
CAMERA_HELP = "Windows 설정 > 개인 정보 및 보안 > 카메라"
SETTINGS_URL = {"camera": "ms-settings:privacy-webcam"}
HOTKEY_TEXT = "Ctrl+Alt+P"
FILE_MANAGER = "탐색기"
TRAY_NAME = "작업 표시줄 오른쪽 아래 트레이"
NEEDS_KEY_PERMISSION = False    # Windows 는 키 입력을 보내는 데 따로 권한이 필요 없다


def _read_consent(root, path):
    import winreg
    try:
        with winreg.OpenKey(root, path) as key:
            return winreg.QueryValueEx(key, "Value")[0]
    except OSError:
        return None


def camera_status():
    """개인 정보 설정의 카메라 허용 여부. 꺼져 있으면 2, 켜져 있으면 3, 알 수 없으면 None.

    전체 카메라 접근(webcam), 데스크톱 앱 접근(webcam\\NonPackaged), 관리자가 끈 경우(HKLM) 중 하나라도
    Deny 면 꺼진 것으로 본다.
    """
    if not IS_WIN:
        return None
    try:
        import winreg
    except ImportError:
        return None
    values = [_read_consent(winreg.HKEY_LOCAL_MACHINE, WEBCAM_KEY),
              _read_consent(winreg.HKEY_CURRENT_USER, WEBCAM_KEY),
              _read_consent(winreg.HKEY_CURRENT_USER, WEBCAM_KEY + r"\NonPackaged")]
    if "Deny" in values:
        return 2
    if "Allow" in values:
        return 3
    return None


def accessibility_trusted(prompt=False):
    """Windows 는 SendInput 에 권한이 필요 없다(관리자 권한 창에는 키가 안 가는 것만 예외)."""
    return IS_WIN


def open_settings(kind):
    url = SETTINGS_URL.get(kind)
    if IS_WIN and url:
        os.startfile(url)


def reveal(path):
    """탐색기를 열고 파일을 선택해 보여 준다."""
    if IS_WIN:
        subprocess.Popen(["explorer", f"/select,{Path(path)}"])


# ---- 로그인 시 자동 실행 (HKCU\...\Run) ----
def launch_command(root):
    """Run 레지스트리에 넣을 명령. 빌드한 exe 면 exe 자체, 개발 중이면 콘솔 창 없는 pythonw 로 launcher.py."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}"'
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    if pythonw.exists():
        exe = pythonw
    return f'"{exe}" "{Path(root) / "packaging" / "launcher.py"}"'


def autostart_enabled():
    if not IS_WIN:
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.QueryValueEx(key, APP_ID)
        return True
    except OSError:
        return False


def set_autostart(enabled, root):
    if not IS_WIN:
        return
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, APP_ID, 0, winreg.REG_SZ, launch_command(root))
        else:
            try:
                winreg.DeleteValue(key, APP_ID)
            except FileNotFoundError:
                pass


# ---- 전역 단축키 (RegisterHotKey: 다른 앱이 앞에 있어도 WM_HOTKEY 가 이 스레드로 온다) ----
KEY_P = 0x50                       # VK_P
CONTROL, OPTION = 0x0002, 0x0001   # MOD_CONTROL, MOD_ALT (macOS 이름에 맞춤: Option = Alt)
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
HOTKEY_BASE = 0xB000               # 이 앱이 쓰는 단축키 id 시작 번호


def _native_filter_base():
    from PySide6.QtCore import QAbstractNativeEventFilter
    return QAbstractNativeEventFilter


class GlobalHotKeys:
    """앱이 앞에 없어도 눌리는 단축키. Qt 메인 스레드(이벤트 루프)에서 등록하고, 콜백도 거기서 불린다.

    창 없이(hwnd=NULL) 등록하면 WM_HOTKEY 가 스레드 메시지로 오고, Qt 는 그것을 "windows_dispatcher_MSG"
    네이티브 이벤트로 넘겨 준다.
    """

    def __init__(self):
        self.callbacks, self.filter = {}, None
        if not IS_WIN:
            return
        try:
            from PySide6.QtCore import QCoreApplication
            from ctypes import wintypes
            self.user32 = ctypes.WinDLL("user32", use_last_error=True)
            self.user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
            self.user32.RegisterHotKey.restype = wintypes.BOOL
            self.user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
            self.filter = _make_filter(self.callbacks)
            QCoreApplication.instance().installNativeEventFilter(self.filter)
        except (OSError, AttributeError, ImportError) as err:
            print(f"전역 단축키를 준비하지 못했습니다: {err}", flush=True)
            self.filter = None

    def register(self, key, modifiers, callback):
        if self.filter is None:
            return False
        hid = HOTKEY_BASE + len(self.callbacks) + 1
        if not self.user32.RegisterHotKey(None, hid, modifiers | MOD_NOREPEAT, key):
            # 다른 프로그램이 같은 조합을 이미 쓰고 있으면 실패한다(ERROR_HOTKEY_ALREADY_REGISTERED)
            print(f"전역 단축키 등록 실패 (오류 {ctypes.get_last_error()})", flush=True)
            return False
        self.callbacks[hid] = callback
        return True

    def unregister_all(self):
        if self.filter is None:
            return
        for hid in list(self.callbacks):
            self.user32.UnregisterHotKey(None, hid)
        self.callbacks.clear()


def hotkey_id(message_address):
    """MSG 구조체 주소 -> WM_HOTKEY 면 단축키 id, 아니면 None."""
    from ctypes import wintypes
    msg = wintypes.MSG.from_address(message_address)
    if msg.message != WM_HOTKEY:
        return None
    return int(msg.wParam)


def _make_filter(callbacks):
    base = _native_filter_base()

    class HotKeyFilter(base):
        def nativeEventFilter(self, event_type, message):
            if bytes(event_type) not in (b"windows_dispatcher_MSG", b"windows_generic_MSG"):
                return False, 0
            try:
                hid = hotkey_id(int(message))
            except (TypeError, ValueError):
                return False, 0
            callback = callbacks.get(hid)
            if callback is None:
                return False, 0
            try:
                callback()
            except Exception as err:   # 예외가 Qt 네이티브 루프로 넘어가지 않게 한다
                print(f"단축키 처리 실패: {err}", flush=True)
            return True, 0

    return HotKeyFilter()


# ---- 오버레이를 슬라이드쇼 위에 유지 ----
def float_over_fullscreen(win_id):
    """오버레이 창을 HWND_TOPMOST 로 다시 올린다. PowerPoint 슬라이드쇼 등 다른 창이 앞으로 와도 덮지 않게
    트레이 앱이 주기적으로 부른다. 포커스는 가져오지 않는다."""
    from PySide6.QtGui import QGuiApplication
    if not IS_WIN or QGuiApplication.platformName() != "windows":
        return False
    try:
        user32 = ctypes.windll.user32
        HWND_TOPMOST = ctypes.c_void_p(-1)
        flags = 0x0001 | 0x0002 | 0x0010 | 0x0200   # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOOWNERZORDER
        return bool(user32.SetWindowPos(ctypes.c_void_p(int(win_id)), HWND_TOPMOST, 0, 0, 0, 0, flags))
    except (OSError, AttributeError, ValueError):
        return False
