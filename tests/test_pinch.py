"""꼬집기 프로토타입 행동 테스트. 카메라, OS 입력 없이 실행한다."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from apps.win_click import absolute_position
from pointer.detector import ClassicDetector
from pointer.pinch import PinchFrame, PinchGesture
from tests.synth import hand_mask, render


def silhouette(thumb, index):
    mask = hand_mask(fingers=())[0].astype(np.uint8)
    if index:
        cv2.line(mask, (150, 95), index, 1, 13)
    if thumb:
        cv2.line(mask, (140, 112), thumb, 1, 13)
    return render(mask.astype(bool))


AIM = (None, (155, 35))
OPEN = ((105, 96), (155, 35))
APPROACH = [((105, 90), (147, 39)), ((111, 80), (143, 46)), ((114, 77), (137, 48)),
            ((117, 72), (134, 51))]
CLOSED = ((119, 70), (132, 56))


@pytest.fixture(scope="module")
def observations():
    det = ClassicDetector(scale=1, pinch=True)
    return {pose: det.detect(silhouette(*pose))
            for pose in (AIM, OPEN, *APPROACH, CLOSED, (None, None))}


def frame(seq, out):
    return PinchFrame(seq, seq / 30, out.palm, out.tip_px if out.active else None, out.pair)


def test_classic_click_at_locked_dot_once_then_reaim(observations):
    """실제 합성 BGR -> 피부/윤곽 -> 두 끝의 접근. 1손가락 gate는 중간에 꺼져도 된다."""
    gesture = PinchGesture()
    assert observations[AIM].active and not observations[OPEN].active
    seq, clicks = 0, []
    for anchor in ((321, 240), (43, 82)):
        poses = [AIM] * 8 + [OPEN] * 2 + APPROACH + [CLOSED] * 10
        for i, pose in enumerate(poses):
            seq += 1
            f = frame(seq, observations[pose])
            # 꼬집기 시작 뒤의 손 위치를 클릭 좌표로 쓰지 않아야 한다.
            dot = anchor if i <= 8 else (777, 555)
            for _ in range(3):  # 90Hz 렌더, 30Hz 카메라
                click = gesture.update(f, f.time, dot)
                if click is not None:
                    clicks.append(click)
        assert clicks[-1] == anchor
    assert clicks == [(321, 240), (43, 82)]


@pytest.mark.parametrize("interruption", [
    "fist", "lost", "stale", "skipped", "disabled", "hand-jump", "unstable-aim", "no-approach",
])
def test_incomplete_or_interrupted_sequence_never_clicks(observations, interruption):
    gesture = PinchGesture()
    poses = [AIM] * 8 + [OPEN] * 2 + APPROACH + [CLOSED] * 6
    if interruption == "no-approach":
        poses[10:14] = [CLOSED] * 4
    for i, pose in enumerate(poses):
        seq = i + int(interruption == "skipped" and i >= 13)
        f = frame(seq, observations[pose])
        now, enabled, dot = f.time, True, (421, 177)
        if interruption == "unstable-aim" and pose == AIM:
            dot = (20 * i, 177)
        if i == 13:
            if interruption == "fist":
                f = frame(seq, observations[None, None])
            elif interruption == "lost":
                f = PinchFrame(seq, f.time, None, None, None)
            elif interruption == "stale":
                # UI 정지 후 다시 읽은 같은 샘플. 한 번 처리된 데이터여도 상태가 취소되어야 한다.
                assert gesture.update(f, now, dot) is None
                now += 0.3
            elif interruption == "disabled":
                enabled = False
            elif interruption == "hand-jump":
                f = replace(f, palm=(f.palm[0] + 80, *f.palm[1:]))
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
def test_mock_overlay_uses_rendered_dot_and_interlocks(observations, monkeypatch, interrupt):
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
    poses = [AIM] * 14 + [OPEN] * 2 + APPROACH + [CLOSED] * 6
    for i, pose in enumerate(poses):
        now = i / 30
        out = observations[pose]
        tracker.tip, tracker.tip_time, tracker.active = out.tip, now, out.active
        tracker.pinch_frame = frame(i, out)
        if i == 13:
            tracker.tip = (out.tip[0] + 0.007, out.tip[1])  # 마지막 조준: 필터 목표와 실제 점이 미세하게 다름
        if i == 14:
            expected = (laser.pos.x(), laser.pos.y())
            assert expected != (control.target.x(), control.target.y())
        if i == 20 and interrupt == "laser-off":
            laser.enabled = False
        if i == 20 and interrupt == "calibrating":
            control.start_calibration()
        for _ in range(2):
            control.tick()
            now += 1 / 60
        if 14 <= i < 20:
            assert not out.active and control.gesture.anchor == expected
            assert (laser.pos.x(), laser.pos.y()) == expected
        if i == 20:  # 해제해도 진행중이던 꼬집기는 소생하지 않는다
            laser.enabled = True
            if control.cal is not None:
                control.cancel_calibration()
    assert control.click_count == (1 if interrupt is None else 0)
    if interrupt is None:
        assert f"화면 ({round(expected[0])}, {round(expected[1])})" in control.notice


def test_gradual_open_and_thumb_merging_into_index_still_clicks(observations):
    """실제 녹화에서: 엄지는 조금씩 벌어지고, 다 붙이면 검지와 한 덩어리가 되어 두 끝이 사라진다."""
    det = ClassicDetector(scale=1, pinch=True)
    opening = [det.detect(silhouette(thumb, AIM[1])) for thumb in ((122, 84), (113, 91))]
    gesture = PinchGesture()
    outs = [observations[AIM]] * 8 + opening + [observations[OPEN]] * 2 + [observations[p] for p in APPROACH + [AIM]]
    clicks = []
    for i, out in enumerate(outs):
        f = frame(i, out)
        click = gesture.update(f, f.time, (321, 240))
        if click is not None:
            clicks.append(click)
    assert clicks == [(321, 240)]
