"""Windows 트레이 앱 부분(apps.winsys). 실제 Windows API 대신 가짜 winreg·MSG 로 로직만 확인한다."""
import ctypes
import sys
import types
from ctypes import wintypes

import pytest

from apps import winsys


class FakeWinreg(types.ModuleType):
    HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_SET_VALUE, REG_SZ = "HKCU", "HKLM", 2, 1

    def __init__(self, values=None):
        super().__init__("winreg")
        self.values = dict(values or {})   # (root, path, name) -> value

    class _Key:
        def __init__(self, root, path):
            self.root, self.path = root, path

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def OpenKey(self, root, path, *_):
        if not any(r == root and p == path for r, p, _ in self.values) and path != winsys.RUN_KEY:
            raise FileNotFoundError(path)
        return self._Key(root, path)

    def QueryValueEx(self, key, name):
        try:
            return self.values[(key.root, key.path, name)], self.REG_SZ
        except KeyError:
            raise FileNotFoundError(name) from None

    def SetValueEx(self, key, name, _reserved, _kind, value):
        self.values[(key.root, key.path, name)] = value

    def DeleteValue(self, key, name):
        try:
            del self.values[(key.root, key.path, name)]
        except KeyError:
            raise FileNotFoundError(name) from None


@pytest.fixture
def fake_windows(monkeypatch):
    def install(values=None):
        reg = FakeWinreg(values)
        monkeypatch.setattr(winsys, "IS_WIN", True)
        monkeypatch.setitem(sys.modules, "winreg", reg)
        return reg
    return install


def test_noop_off_windows(monkeypatch):
    monkeypatch.setattr(winsys, "IS_WIN", False)
    assert winsys.camera_status() is None
    assert winsys.accessibility_trusted() is False
    assert winsys.autostart_enabled() is False
    winsys.set_autostart(True, "C:/repo")   # 아무것도 안 한다
    winsys.open_settings("camera")
    winsys.reveal("x.npz")
    assert winsys.GlobalHotKeys().register(winsys.KEY_P, winsys.CONTROL | winsys.OPTION, lambda: None) is False


def test_camera_status_reads_privacy_settings(fake_windows):
    key = winsys.WEBCAM_KEY
    fake_windows()
    assert winsys.camera_status() is None          # 설정 값이 없으면 모른다
    fake_windows({("HKCU", key, "Value"): "Allow", ("HKCU", key + r"\NonPackaged", "Value"): "Allow"})
    assert winsys.camera_status() == 3
    # 카메라는 켜져 있어도 '데스크톱 앱 접근'이 꺼져 있으면 열리지 않는다
    fake_windows({("HKCU", key, "Value"): "Allow", ("HKCU", key + r"\NonPackaged", "Value"): "Deny"})
    assert winsys.camera_status() == 2
    fake_windows({("HKLM", key, "Value"): "Deny", ("HKCU", key, "Value"): "Allow"})   # 관리자가 끔
    assert winsys.camera_status() == 2


def test_autostart_writes_run_key(fake_windows, monkeypatch, tmp_path):
    reg = fake_windows()
    monkeypatch.setattr(winsys.sys, "executable", str(tmp_path / "python.exe"))
    (tmp_path / "pythonw.exe").write_text("")
    assert not winsys.autostart_enabled()
    winsys.set_autostart(True, tmp_path / "repo")
    assert winsys.autostart_enabled()
    command = reg.values[("HKCU", winsys.RUN_KEY, winsys.APP_ID)]
    assert "pythonw.exe" in command and "launcher.py" in command and command.count('"') == 4
    winsys.set_autostart(False, tmp_path / "repo")
    winsys.set_autostart(False, tmp_path / "repo")   # 이미 없어도 괜찮다
    assert not winsys.autostart_enabled()

    monkeypatch.setattr(winsys.sys, "frozen", True, raising=False)
    monkeypatch.setattr(winsys.sys, "executable", r"C:\Apps\Finger Laser\FingerLaser.exe")
    assert winsys.launch_command("ignored") == r'"C:\Apps\Finger Laser\FingerLaser.exe"'


def test_hotkey_id_from_msg():
    msg = wintypes.MSG()
    msg.message, msg.wParam = winsys.WM_HOTKEY, winsys.HOTKEY_BASE + 1
    assert winsys.hotkey_id(ctypes.addressof(msg)) == winsys.HOTKEY_BASE + 1
    msg.message = 0x0100   # WM_KEYDOWN
    assert winsys.hotkey_id(ctypes.addressof(msg)) is None


def test_hotkey_filter_calls_callback():
    pytest.importorskip("PySide6.QtCore")
    calls = []
    hid = winsys.HOTKEY_BASE + 1
    filt = winsys._make_filter({hid: lambda: calls.append(1)})
    msg = wintypes.MSG()
    msg.message, msg.wParam = winsys.WM_HOTKEY, hid
    assert filt.nativeEventFilter(b"windows_dispatcher_MSG", ctypes.addressof(msg))[0] is True
    assert filt.nativeEventFilter(b"xcb_generic_event_t", ctypes.addressof(msg))[0] is False
    msg.wParam = hid + 5
    assert filt.nativeEventFilter(b"windows_dispatcher_MSG", ctypes.addressof(msg))[0] is False
    assert calls == [1]


def test_tray_icons_render_for_both_platforms():
    pytest.importorskip("PySide6.QtWidgets")
    from apps import menubar
    app = menubar.QApplication.instance() or menubar.QApplication(["test", "-platform", "offscreen"])
    assert app is not None
    for mask in (True, False):
        for paused in (True, False):
            icon = menubar.tray_icon(paused, mask=mask)
            assert not icon.isNull() and icon.isMask() == mask


def test_tray_app_runs_with_windows_backend(tmp_path, monkeypatch):
    """Windows 백엔드(apps.winsys)를 골랐을 때 트레이 앱이 뜨고 넘기기 키를 실제로 보내는 모드가 되는지."""
    pytest.importorskip("PySide6.QtWidgets")
    from apps import menubar, overlay, settings
    from tests.test_menubar import FakeCamera

    monkeypatch.setattr(winsys, "IS_WIN", True)          # winreg 가 없으니 camera_status 는 None(모름)
    monkeypatch.setattr(menubar, "system", winsys)
    monkeypatch.setattr(menubar, "IS_WIN", True)
    monkeypatch.setattr(overlay, "open_camera", lambda index=0: FakeCamera())
    monkeypatch.setattr(overlay, "load_calibration", lambda *_: (None, None))
    monkeypatch.setattr(menubar, "load_calibration", lambda *_: (None, None))
    path = tmp_path / "settings.json"
    settings.Settings(onboarded=True, swipe=True).save(path)
    original = settings.Settings.load.__func__
    monkeypatch.setattr(settings.Settings, "load", classmethod(lambda cls: original(cls, path)))
    monkeypatch.setattr(settings.Settings, "save", lambda self: None)
    app = menubar.QApplication.instance() or menubar.QApplication(["test", "-platform", "offscreen"])

    m = menubar.MenuBarApp(app)
    try:
        assert m.controller.swipe_mode == "keys"           # Windows 는 권한 없이 키를 보낸다
        assert "권한" not in m.status_text()
        m._tray_clicked(menubar.QSystemTrayIcon.ActivationReason.Trigger)   # 좌클릭에도 메뉴
        m.menu.hide()
        m.show_wizard()                                    # 권한 페이지가 손쉬운 사용 없이 만들어진다
        m.wizard.currentPage().update_status()
        m.wizard.reject()
        m.refresh()
    finally:
        m.controller.tracker.stop_event.set()
        m.tracker.join(timeout=2)
        m.tray.hide()
        m.overlay.close()
