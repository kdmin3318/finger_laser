import json
import time

import numpy as np
import pytest

from apps.settings import Settings, euro_params, pinch_close_ratio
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
    assert pinch_close_ratio(5) == pytest.approx(PinchGesture.CLOSE)
    cutoffs = [euro_params(s)[0] for s in range(1, 11)]
    assert cutoffs == sorted(cutoffs, reverse=True)       # 보정을 높일수록 차단 주파수가 낮다
    ratios = [pinch_close_ratio(s) for s in range(1, 11)]
    assert ratios == sorted(ratios) and 0.7 < ratios[0] and ratios[-1] < PinchGesture.HOLD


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
    monkeypatch.setattr(menubar.system, "accessibility_trusted", lambda prompt=False: True)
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


def test_diagnostic_recording_replays_identically(tmp_path):
    """진단 녹화를 다시 돌리면 녹화 때와 같은 검출 결과가 나와야 원인을 재현할 수 있다."""
    import cv2

    from apps import diag
    from apps.common import DEFAULT_REGION
    from pointer.detector import ClassicDetector
    from tests.synth import hand_mask, render

    def camera_frame(i):
        fingers = (-90,) if i < 6 else (-150, -120, -90, -60)
        mask = hand_mask(center=(150 + 2 * i, 115), fingers=fingers)[0]
        small = render(mask, seed=i)
        frame = np.empty((720, 1280, 3), np.uint8)
        frame[:] = (70, 95, 60)
        frame[40:40 + 540, 800:800 + 480] = cv2.resize(small, (960, 540), interpolation=cv2.INTER_NEAREST)[:, 240:720]
        return frame

    det = ClassicDetector(region=DEFAULT_REGION, pinch=True)
    for _ in range(20):
        det.add_background(np.full((720, 1280, 3), (70, 95, 60), np.uint8))
    recorder = diag.Recorder({"note": "테스트"})
    live = []
    for i in range(12):
        frame = camera_frame(i)
        recorder.label = i // 6
        recorder.add(i, i / 30, frame, det)
        out = det.detect(frame)
        live.append((out.fingers, out.tip_px, out.palm, out.open_hand))
        recorder.add_ui(i / 30, i, (100.0 + i, 200.0), 1.0, True, False, "aim")
    assert any(fingers == 1 for fingers, *_ in live) and any(fingers >= 3 for fingers, *_ in live)

    rec = diag.load(recorder.save(tmp_path / "diag.npz"))
    assert rec["meta"]["note"] == "테스트" and list(rec["labels"]) == [0] * 6 + [1] * 6
    rows = diag.replay(rec)
    assert [(r["fingers"], r["tip"], r["palm"], r["open"]) for r in rows] == live
    assert rows[3]["dot"] == (103.0, 200.0)
