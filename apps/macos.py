"""메뉴바 앱용 macOS 기능: 권한 확인, 시스템 설정 열기, 로그인 시 자동 실행, 전역 단축키.

추가 패키지(pyobjc) 없이 ctypes 로 시스템 프레임워크를 부른다. macOS 가 아니면 모두 조용히 아무것도 안 한다.
Windows 에서는 같은 이름의 함수를 apps.winsys 가 제공한다(apps.menubar 가 골라 쓴다).
"""
import ctypes
import plistlib
import subprocess
import sys
from pathlib import Path

IS_MAC = sys.platform == "darwin"
FRAMEWORKS = "/System/Library/Frameworks"
BUNDLE_ID = "com.sjlog.fingerlaser"
AGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{BUNDLE_ID}.plist"

CAMERA_STATUS = {0: "아직 묻지 않음", 1: "제한됨", 2: "거부됨", 3: "허용됨"}
CAMERA_HELP = "설정 > 개인정보 보호 > 카메라"
HOTKEY_TEXT = "⌃⌥P"
FILE_MANAGER = "Finder"
TRAY_NAME = "메뉴바"
NEEDS_KEY_PERMISSION = True     # 키 입력을 보내려면 손쉬운 사용 권한이 필요하다
SETTINGS_URL = {
    "camera": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
}


def _lib(name):
    return ctypes.cdll.LoadLibrary(f"{FRAMEWORKS}/{name}.framework/{name}")


def camera_status():
    """AVCaptureDevice 카메라 권한 상태(0 미정, 1 제한, 2 거부, 3 허용). 알 수 없으면 None."""
    if not IS_MAC:
        return None
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        avf = _lib("AVFoundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = (ctypes.c_char_p,)
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = (ctypes.c_char_p,)
        send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)
        media = ctypes.c_void_p.in_dll(avf, "AVMediaTypeVideo").value
        cls = objc.objc_getClass(b"AVCaptureDevice")
        return int(send(cls, objc.sel_registerName(b"authorizationStatusForMediaType:"), media))
    except (OSError, ValueError, AttributeError):
        return None


def accessibility_trusted(prompt=False):
    """손쉬운 사용 권한(키 입력 보내기). prompt=True 면 macOS 가 허용 안내 창을 띄운다."""
    if not IS_MAC:
        return False
    try:
        services = _lib("ApplicationServices")
        if not prompt:
            services.AXIsProcessTrusted.restype = ctypes.c_bool
            return bool(services.AXIsProcessTrusted())
        cf = _lib("CoreFoundation")
        cf.CFDictionaryCreate.restype = ctypes.c_void_p
        cf.CFDictionaryCreate.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                          ctypes.POINTER(ctypes.c_void_p), ctypes.c_long,
                                          ctypes.c_void_p, ctypes.c_void_p)
        cf.CFRelease.argtypes = (ctypes.c_void_p,)
        key = ctypes.c_void_p.in_dll(services, "kAXTrustedCheckOptionPrompt")
        true = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue")
        keys, values = (ctypes.c_void_p * 1)(key.value), (ctypes.c_void_p * 1)(true.value)
        options = cf.CFDictionaryCreate(None, keys, values, 1,
                                        ctypes.addressof(ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
                                        ctypes.addressof(ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")))
        services.AXIsProcessTrustedWithOptions.restype = ctypes.c_bool
        services.AXIsProcessTrustedWithOptions.argtypes = (ctypes.c_void_p,)
        trusted = bool(services.AXIsProcessTrustedWithOptions(options))
        cf.CFRelease(options)
        return trusted
    except (OSError, ValueError, AttributeError):
        return False


def open_settings(kind):
    if IS_MAC:
        subprocess.Popen(["open", SETTINGS_URL[kind]])


def reveal(path):
    """Finder 를 열고 파일을 선택해 보여 준다."""
    if IS_MAC:
        subprocess.Popen(["open", "-R", str(path)])


# ---- 로그인 시 자동 실행 (LaunchAgent) ----
def launch_command():
    if getattr(sys, "frozen", False):
        return [sys.executable]                      # FingerLaser.app/Contents/MacOS/FingerLaser
    return [sys.executable, "-m", "apps.menubar"]


def autostart_enabled():
    return AGENT_PATH.exists()


def set_autostart(enabled, root):
    if not IS_MAC:
        return
    if not enabled:
        AGENT_PATH.unlink(missing_ok=True)
        return
    agent = dict(Label=BUNDLE_ID, ProgramArguments=launch_command(), RunAtLoad=True,
                 WorkingDirectory=str(root), ProcessType="Interactive")
    AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGENT_PATH.write_bytes(plistlib.dumps(agent))


# ---- 전역 단축키 (Carbon RegisterEventHotKey: 손쉬운 사용 권한이 필요 없다) ----
def _fourcc(text):
    return int.from_bytes(text.encode("ascii"), "big")


class _HotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


class _EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
KEY_P, CONTROL, OPTION = 35, 0x1000, 0x0800     # kVK_ANSI_P, controlKey, optionKey


class GlobalHotKeys:
    """앱이 앞에 없어도 눌리는 단축키. callbacks: {id: 함수}. Qt 메인 스레드에서 불린다."""

    def __init__(self):
        self.callbacks, self.refs, self._handler = {}, [], None
        self.carbon = None
        if not IS_MAC:
            return
        try:
            carbon = _lib("Carbon")
            carbon.GetApplicationEventTarget.restype = ctypes.c_void_p
            carbon.InstallEventHandler.argtypes = (ctypes.c_void_p, _HANDLER, ctypes.c_uint32,
                                                   ctypes.POINTER(_EventTypeSpec), ctypes.c_void_p,
                                                   ctypes.c_void_p)
            carbon.RegisterEventHotKey.argtypes = (ctypes.c_uint32, ctypes.c_uint32, _HotKeyID,
                                                   ctypes.c_void_p, ctypes.c_uint32,
                                                   ctypes.POINTER(ctypes.c_void_p))
            carbon.GetEventParameter.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                                 ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                 ctypes.c_void_p)
            self._handler = _HANDLER(self._on_event)
            spec = _EventTypeSpec(_fourcc("keyb"), 5)   # kEventHotKeyPressed
            if carbon.InstallEventHandler(carbon.GetApplicationEventTarget(), self._handler, 1,
                                          ctypes.byref(spec), None, None) == 0:
                self.carbon = carbon
        except (OSError, AttributeError):
            self.carbon = None

    def register(self, key, modifiers, callback):
        if self.carbon is None:
            return False
        hid = _HotKeyID(_fourcc("FLsr"), len(self.callbacks) + 1)
        ref = ctypes.c_void_p()
        status = self.carbon.RegisterEventHotKey(key, modifiers, hid, self.carbon.GetApplicationEventTarget(),
                                                 0, ctypes.byref(ref))
        if status != 0:
            return False
        self.callbacks[hid.id] = callback
        self.refs.append(ref)
        return True

    def _on_event(self, _call_ref, event, _data):
        hid = _HotKeyID()
        self.carbon.GetEventParameter(event, _fourcc("----"), _fourcc("hkid"), None,
                                      ctypes.sizeof(hid), None, ctypes.byref(hid))
        callback = self.callbacks.get(hid.id)
        if callback is not None:
            try:
                callback()
            except Exception as err:   # 콜백 예외가 Carbon 으로 넘어가면 앱이 죽는다
                print(f"단축키 처리 실패: {err}", flush=True)
        return 0


def float_over_fullscreen(win_id):
    """오버레이 창을 모든 데스크톱(Space)과 전체 화면 슬라이드쇼 위에도 보이게 한다."""
    from PySide6.QtGui import QGuiApplication
    # offscreen 등 다른 플랫폼 플러그인에서는 winId 가 NSView 가 아니라 objc 호출이 바로 죽는다
    if not IS_MAC or QGuiApplication.platformName() != "cocoa":
        return False
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = (ctypes.c_char_p,)
        addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(addr)
        set_long = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(addr)
        window = get(int(win_id), objc.sel_registerName(b"window"))   # Qt winId 는 NSView*
        if not window:
            return False
        # canJoinAllSpaces | stationary | fullScreenAuxiliary
        set_long(window, objc.sel_registerName(b"setCollectionBehavior:"), (1 << 0) | (1 << 4) | (1 << 8))
        set_long(window, objc.sel_registerName(b"setLevel:"), 25)       # NSStatusWindowLevel
        # Qt 의 Tool 창은 NSPanel 이라 다른 앱(슬라이드쇼)이 앞에 오면 숨는다. 숨지 않게 한다
        set_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(addr)
        set_bool(window, objc.sel_registerName(b"setHidesOnDeactivate:"), False)
        return True
    except (OSError, ValueError, AttributeError):
        return False
