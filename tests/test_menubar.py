import json
import time

import numpy as np
import pytest

from apps.settings import Settings, euro_params, pinch_thresholds
from pointer.pinch import PinchGesture


def test_settings_roundtrip_and_bad_values(tmp_path):
    path = tmp_path / "settings.json"
    assert Settings.load(path) == Settings()
    s = Settings(camera=1, laser_color="#3c8cff", laser_size=1.4, swipe=True)
    s.save(path)
    assert Settings.load(path) == s
    path.write_text(json.dumps({"camera": "x", "laser_size": 2, "draw": 1, "unknown": 3}), encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.camera == 0 and loaded.laser_size == 2.0 and loaded.draw is False
    path.write_text("{broken", encoding="utf-8")
    assert Settings.load(path) == Settings()


def test_default_levels_keep_existing_tuning():
    assert euro_params(5) == pytest.approx((1.0, 0.007))
    assert pinch_thresholds(5) == pytest.approx((PinchGesture.OPEN, PinchGesture.CLOSE))
    cutoffs = [euro_params(s)[0] for s in range(1, 11)]
    assert cutoffs == sorted(cutoffs, reverse=True)       # 보정을 높일수록 차단 주파수가 낮다
    for s in range(1, 11):
        open_, close = pinch_thresholds(s)
        assert close < open_


class FakeCamera:
    def read(self):
        time.sleep(0.02)
        return True, np.full((720, 1280, 3), 80, np.uint8)

    def release(self):
        pass


def test_menubar_toggles_apply_without_restart(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    from apps import menubar, overlay, settings

    monkeypatch.setattr(overlay, "open_camera", lambda index=0: FakeCamera())
    monkeypatch.setattr(overlay, "load_calibration", lambda *_: (None, None))
    monkeypatch.setattr(menubar, "load_calibration", lambda *_: (None, None))
    path = tmp_path / "settings.json"
    Settings(onboarded=True).save(path)
    original = Settings.load.__func__
    monkeypatch.setattr(settings.Settings, "load", classmethod(lambda cls: original(cls, path)))
    monkeypatch.setattr(settings.Settings, "save", lambda self: None)
    monkeypatch.setattr(menubar.macos, "accessibility_trusted", lambda prompt=False: True)
    app = menubar.QApplication.instance() or menubar.QApplication(["test", "-platform", "offscreen"])

    m = menubar.MenuBarApp(app)
    try:
        assert m.controller.draw is None and m.controller.swipe_mode == "off" and m.tracker.swipe is None
        m.draw_action.setChecked(True)
        m.swipe_action.setChecked(True)
        assert m.controller.draw is not None and m.controller.swipe_mode == "keys" and m.tracker.swipe is not None
        m.laser_action.setChecked(False)               # 레이저를 끄면 조준할 점이 없으니 판서도 꺼진다
        assert not m.overlay.show_dot and m.controller.draw is None
        m.toggle_pause()
        assert not m.overlay.enabled
        m.toggle_pause()
        m.toggle_calibration()
        m.toggle_pause()                               # 캘리브레이션 중 단축키는 취소
        assert m.controller.cal is None and m.overlay.enabled

        m.show_wizard()
        for _ in range(3):
            m.wizard.next()
        assert m.practice and m.controller.swipe_mode == "mock"   # 연습 중에는 실제 키를 보내지 않는다
        m.wizard.reject()
        assert not m.practice and m.controller.swipe_mode == "keys" and not m.settings.laser
    finally:
        m.controller.tracker.stop_event.set()
        m.tracker.join(timeout=2)
        m.tray.hide()
        m.overlay.close()
