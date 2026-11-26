"""꼬집기 행동 테스트. 카메라, OS 입력 없이 실행한다. 손 모양은 실제 녹화에서 잰 수치(tests/hands.py)를 쓴다."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from apps.win_click import absolute_position
from pointer.detector import ClassicDetector
from pointer.pinch import PinchGesture
from tests.hands import pinch_frame
from tests.synth import hand_mask, render


def silhouette(thumb, index):
    mask = hand_mask(fingers=())[0].astype(np.uint8)
    if index:
        cv2.line(mask, (150, 95), index, 1, 13)
    if thumb:
        cv2.line(mask, (140, 112), thumb, 1, 13)
    return render(mask.astype(bool))


AIM = (None, (155, 35))
CLICK = ["point"] * 8 + ["open"] * 6 + ["bend", "half"] + ["pinched"] * 10


def test_click_at_locked_dot_once_then_reopen():
    """엄지를 벌린 채 조준 -> 검지를 접어 붙임. 접기 시작한 뒤의 손 위치는 클릭 좌표가 아니다."""
    gesture = PinchGesture()
    seq, clicks = 0, []
    for anchor in ((321, 240), (43, 82)):
        for i, pose in enumerate(CLICK):
            seq += 1
            f = pinch_frame(seq, pose)
            dot = anchor if i <= 14 else (777, 555)
            for _ in range(3):  # 90Hz 렌더, 30Hz 카메라
                click = gesture.update(f, f.time, dot)
                if click is not None:
                    clicks.append(click)
            assert gesture.tracking == (pose == "open")     # 벌린 동안에만 점이 손끝을 따라간다
            assert (gesture.anchor == anchor) == (pose in ("bend", "half"))
        assert clicks[-1] == anchor
    assert clicks == [(321, 240), (43, 82)]


@pytest.mark.parametrize("interruption", [
    "lost", "stale", "skipped", "disabled", "hand-jump", "open-hand", "thumb-folded", "one-frame-open", "no-dot",
])
def test_incomplete_or_interrupted_sequence_never_clicks(interruption):
    gesture = PinchGesture()
    poses = list(CLICK)
    if interruption == "thumb-folded":       # 엄지만 다시 접음: 검지는 그대로 서 있다
        poses[14:16] = ["point"] * 5
    elif interruption == "one-frame-open":   # 손가락 수가 한 프레임만 2로 튄 것
        poses[8:14] = ["open"]
    for i, pose in enumerate(poses):
        seq = i + int(interruption == "skipped" and i >= 15)
        f = pinch_frame(seq, pose)
        now, enabled, dot = f.time, True, (421, 177)
        if interruption == "no-dot":         # 레이저가 꺼져 있어 고정할 점이 없다
            dot = None
        if i == 15:
            if interruption == "lost":
                f = pinch_frame(seq, None)
            elif interruption == "stale":
                # UI 정지 후 다시 읽은 같은 샘플. 한 번 처리된 데이터여도 상태가 취소되어야 한다.
                assert gesture.update(f, now, dot) is None
                now += 0.3
            elif interruption == "disabled":
                enabled = False
            elif interruption == "hand-jump":
                f = replace(f, palm=(f.palm[0] + 80, *f.palm[1:]))
            elif interruption == "open-hand":
                f = pinch_frame(seq, "hand")
        assert gesture.update(f, now, dot, enabled) is None


def test_extended_desktop_dpi_and_last_pixel():
    # 왼쪽 모니터: 논리 1280x720, 150% 배율. 주 모니터가 오른쪽에 있다.
    client, desktop = (-1920, -180, 1920, 1080), (-1920, -180, 3840, 1260)
    for local, physical in [((640, 360), (-960, 360)), ((1280, 720), (-1, 899)), ((0, 0), (-1920, -180))]:
        dx, dy = absolute_position(local, (1280, 720), client, desktop)
        assert (desktop[0] + dx * desktop[2] // 65536, desktop[1] + dy * desktop[3] // 65536) == physical
    with pytest.raises(ValueError):
        absolute_position((0, 0), (1280, 720), (-2000, -180, 1920, 1080), desktop)


def test_overlay_saves_first_skin_sample(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    from apps import overlay

    path = tmp_path / "data" / "skin_hist.npy"
    monkeypatch.setattr(overlay, "SKIN_PATH", path)
    tracker = overlay.Tracker(overlay.POINT_ROI, None)
    tracker.detector = ClassicDetector()
    tracker.commands.append("skin")
    tracker._handle_commands(silhouette(*AIM))
    np.testing.assert_array_equal(np.load(path), tracker.detector.skin.hist)


@pytest.mark.parametrize("interrupt", [None, "laser-off", "calibrating"])
def test_mock_overlay_uses_rendered_dot_and_interlocks(monkeypatch, interrupt):
    pytest.importorskip("PySide6.QtWidgets")
    from apps import overlay, win_click

    # Qt는 화면 없이, Tracker는 시작하지 않는다. 실제 입력 경로에 들어가는 것 자체가 실패.
    app = overlay.QApplication.instance() or overlay.QApplication(["test", "-platform", "offscreen"])
    now = 0.0
    monkeypatch.setattr(overlay, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(overlay, "load_calibration", lambda *_: (None, None))
    monkeypatch.setattr(win_click, "left_click", lambda *_: pytest.fail("unexpected OS input"))
    roi = (0, 0, 1, 1)
    tracker = overlay.Tracker(roi, None)
    laser = overlay.LaserOverlay(app.primaryScreen())
    control = overlay.ControlWindow(tracker, laser, roi, pinch_mode="mock")
    control.timer.stop()
    poses = ["point"] * 14 + ["open"] * 8 + ["bend", "half"] + ["pinched"] * 6
    closing = poses.index("bend")
    for i, pose in enumerate(poses):
        now = i / 30
        # 벌린 채 손을 옮기면 점이 따라오고, 접기 시작한 뒤의 손끝 이동은 무시되어야 한다
        tip = (0.4, 0.3) if i < 16 else (0.6, 0.5) if i < closing else (0.2, 0.8)
        tracker.tip, tracker.tip_time, tracker.active = tip, now, pose == "point"
        tracker.pinch_frame = pinch_frame(i, pose, time=now)
        if i == 15:
            aimed = (laser.pos.x(), laser.pos.y())
        if i == closing:
            expected = (laser.pos.x(), laser.pos.y())
            assert abs(expected[0] - aimed[0]) > 0.1 * laser.width()   # 손가락이 2개여도 점은 따라왔다
        if i == closing and interrupt == "laser-off":
            laser.enabled = False
        if i == closing and interrupt == "calibrating":
            control.start_calibration()
        for _ in range(2):
            control.tick()
            now += 1 / 60
        if 14 <= i < closing:
            assert laser.ring == "armed" and control.gesture.anchor is None
        if i == closing and interrupt is None:
            assert control.gesture.anchor == expected and (laser.pos.x(), laser.pos.y()) == expected
        if i == closing:  # 해제해도 진행중이던 꼬집기는 소생하지 않는다
            laser.enabled = True
            if control.cal is not None:
                control.cancel_calibration()
    assert control.click_count == (1 if interrupt is None else 0)
    if interrupt is None:
        assert f"화면 ({round(expected[0])}, {round(expected[1])})" in control.notice


def test_half_bent_hand_releases_the_dot_after_a_while():
    """접다 만 자세로 멈춰 있으면 점을 계속 붙잡아 두지 않는다."""
    gesture = PinchGesture()
    poses = ["point"] * 4 + ["open"] * 4 + ["bend"] * 25
    for i, pose in enumerate(poses):
        f = pinch_frame(i, pose)
        assert gesture.update(f, f.time, (10, 10)) is None
        if i == 10:
            assert gesture.anchor == (10, 10)
    assert gesture.anchor is None
