"""스와이프 넘기기와 판서 행동 테스트. 카메라, OS 입력 없이 실행한다. 판서의 손 모양은 tests/hands.py."""
from types import SimpleNamespace

import pytest

from pointer.detector import ClassicDetector
from pointer.draw import DrawGesture
from pointer.swipe import SwipeFrame, SwipeGesture
from tests.hands import pinch_frame
from tests.synth import hand_mask, render

OPEN_HAND = (-130, -105, -90, -75, -50)
POINT = (-90,)


@pytest.fixture(scope="module")
def hands():
    """손 모양 x 가로 위치별 실제 검출 결과(합성 BGR -> 분할 -> 손바닥, 손가락 수)."""
    det = ClassicDetector(scale=1)
    return {(kind, x): det.detect(render(hand_mask(center=(x, 115), fingers=fingers)[0]))
            for kind, fingers in (("open", OPEN_HAND), ("point", POINT))
            for x in range(70, 251, 10)}


def run_swipe(gesture, hands, kind, xs, t0=0.0, fps=30, seq0=0, dy=0):
    events = []
    for i, x in enumerate(xs):
        out = hands[kind, x]
        palm = (out.palm[0], out.palm[1] + dy * i, out.palm[2])
        f = SwipeFrame(seq0 + i, t0 + i / fps, palm, out.fingers, out.raw_mask.shape[1])
        ev = gesture.update(f)
        assert gesture.update(f) is None   # 같은 프레임을 두 번 넣어도 한 번만 센다
        if ev:
            events.append((ev, round(f.time, 3)))
    return events


def test_open_hand_swipe_left_is_next_once_and_return_is_ignored(hands):
    assert hands["open", 160].fingers >= 3 and hands["point", 160].fingers == 1
    g = SwipeGesture()
    left = list(range(250, 69, -20))          # 10프레임(0.33s)에 180px = 영역 폭의 56%
    events = run_swipe(g, hands, "open", left + [70] * 5)
    assert [e for e, _ in events] == ["next"]
    # 손을 바로 제자리로 되돌리는 움직임은 "이전"이 아니다
    events = run_swipe(g, hands, "open", left[::-1], t0=0.6, seq0=15)
    assert events == []
    # 충분히 쉰 뒤 반대로 쓸면 이전
    events = run_swipe(g, hands, "open", left[::-1], t0=2.5, seq0=40)
    assert [e for e, _ in events] == ["prev"]


@pytest.mark.parametrize("case", ["pointing", "slow", "short", "vertical", "shake", "skipped"])
def test_non_swipes_never_turn_slides(hands, case):
    g = SwipeGesture()
    xs = list(range(250, 69, -20))
    kind, fps, dy, seq_step = "open", 30, 0, 1
    if case == "pointing":                   # 레이저로 화면을 가로질러 가리키는 동작
        kind = "point"
    elif case == "slow":                     # 2초에 걸쳐 천천히 이동
        xs = [x for x in range(250, 69, -10) for _ in range(3)]
    elif case == "short":
        xs = list(range(160, 109, -10))
    elif case == "vertical":                 # 손을 대각선 위로 올리는 동작
        dy = 20
    elif case == "shake":
        xs = [160, 190, 130, 190, 130, 190, 130, 190, 130] * 2
    events = []
    for i, x in enumerate(xs):
        out = hands[kind, x]
        palm = (out.palm[0], out.palm[1] + dy * i, out.palm[2])
        seq = i * (2 if case == "skipped" else seq_step)
        events.append(g.update(SwipeFrame(seq, i / fps, palm, out.fingers, out.raw_mask.shape[1])))
    assert not any(events)


def test_lost_hand_breaks_swipe(hands):
    g = SwipeGesture()
    xs = list(range(250, 69, -20))
    for i, x in enumerate(xs):
        out = hands["open", x]
        palm = None if 3 <= i <= 7 else out.palm   # 손을 5프레임 놓침
        assert g.update(SwipeFrame(i, i / 30, palm, out.fingers, 320)) is None


# ---- 판서 ----
def feed(gesture, frames, dot=(400, 300)):
    events = []
    for f in frames:
        for _ in range(2):  # 60Hz 렌더, 30Hz 카메라
            ev = gesture.update(f, f.time, dot)
            if ev:
                events.append(ev)
    return events


PEN_DOWN = ["point"] * 8 + ["open"] * 4 + ["bend", "half"] + ["pinched"] * 2


def test_pinch_draws_until_thumb_opens():
    g = DrawGesture()
    seq = iter(range(1000))
    events = feed(g, [pinch_frame(next(seq), p) for p in PEN_DOWN])
    assert events == [("down", (400, 300))] and g.pen
    # 꼬집은 채로 손을 움직여도 펜은 붙어 있다
    events = feed(g, [pinch_frame(next(seq), "pinched", shift=(3 * i, -i)) for i in range(1, 6)])
    assert events == [] and g.pen
    events = feed(g, [pinch_frame(next(seq), "open", shift=(15, -5))])
    assert events == [] and g.pen            # 한 프레임만 벌어진 것은 잡음일 수 있다
    events = feed(g, [pinch_frame(next(seq), "open", shift=(15, -5))])
    assert events == [("up",)] and not g.pen
    # 벌린 채로 있다가 다시 붙이면 다음 선이 시작된다(다시 가리키는 자세로 돌아갈 필요 없음)
    events = feed(g, [pinch_frame(next(seq), p, shift=(15, -5)) for p in ["open"] * 3 + ["bend", "half", "pinched"]])
    assert events == [("down", (400, 300))] and g.pen


def test_pen_lifts_when_index_straightens():
    """엄지를 벌리지 않고 검지만 다시 펴도 꼬집기를 푼 것이다."""
    g = DrawGesture()
    feed(g, [pinch_frame(i, p) for i, p in enumerate(PEN_DOWN)])
    n = len(PEN_DOWN)
    assert feed(g, [pinch_frame(n, "point"), pinch_frame(n + 1, "point")]) == [("up",)]
    # 그 뒤 꼬집은 자세만 다시 보여서는 선이 시작되지 않는다(엄지를 벌려야 한다)
    assert feed(g, [pinch_frame(n + 2 + i, "pinched") for i in range(10)]) == []


@pytest.mark.parametrize("interruption", ["lost", "open-hand", "stale", "disabled", "skipped"])
def test_pen_lifts_on_interruptions(interruption):
    g = DrawGesture()
    feed(g, [pinch_frame(i, p) for i, p in enumerate(PEN_DOWN)])
    assert g.pen
    n = len(PEN_DOWN)
    if interruption == "lost":
        frames = [pinch_frame(n + i, None) for i in range(4)]
        assert feed(g, frames[:3]) == [] and g.pen   # 짧은 유실은 버틴다
        assert feed(g, frames[3:]) == [("up",)]
        return
    f = pinch_frame(n, "pinched")
    now, enabled = f.time, True
    if interruption == "open-hand":
        f = pinch_frame(n, "hand")
    elif interruption == "stale":
        now += 0.3
    elif interruption == "disabled":
        enabled = False
    elif interruption == "skipped":
        f = pinch_frame(n + 2, "pinched")
        now = f.time
    assert g.update(f, now, (0, 0), enabled) == ("up",) and not g.pen


def test_fist_hold_erases_once_per_fist():
    g = DrawGesture()
    fist = [pinch_frame(i, "fist") for i in range(40)]
    events = feed(g, fist[:17])                  # 0.53s: 아직
    assert events == []
    events = feed(g, fist[17:40])                # 계속 쥐고 있어도 한 번만
    assert events == [("erase",)]
    feed(g, [pinch_frame(40, "open")])
    events = feed(g, [pinch_frame(41 + i, "fist") for i in range(20)])
    assert events == [("erase",)]


def test_pinched_hand_is_not_a_fist():
    """선을 긋다 손을 놓쳐도, 꼬집은 손이 다시 보일 때 판서가 지워지지 않는다."""
    g = DrawGesture()
    assert feed(g, [pinch_frame(i, "pinched") for i in range(40)]) == []
    # 꼬집은 손이 주먹처럼 뭉개져 보여도, 펜을 뗀 뒤 한 번 풀기 전에는 지우지 않는다
    g = DrawGesture()
    feed(g, [pinch_frame(i, p) for i, p in enumerate(PEN_DOWN)])
    n = len(PEN_DOWN)
    assert feed(g, [pinch_frame(n + i, None) for i in range(4)]) == [("up",)]
    assert feed(g, [pinch_frame(n + 4 + i, "fist") for i in range(40)]) == []


# ---- 앱 연동(화면 없이) ----
@pytest.fixture
def app_env(monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    from apps import keys, overlay

    app = overlay.QApplication.instance() or overlay.QApplication(["test", "-platform", "offscreen"])
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(overlay, "time", SimpleNamespace(perf_counter=lambda: clock.now,
                                                         strftime=lambda *_: ""))
    monkeypatch.setattr(overlay, "load_calibration", lambda *_: (None, None))
    pressed = []
    monkeypatch.setattr(keys, "press", pressed.append)
    return overlay, app, clock, pressed


def test_overlay_draws_stroke_from_aim_point_then_erases_and_undoes(app_env):
    overlay, app, clock, _ = app_env
    roi = (0, 0, 1, 1)
    tracker = overlay.Tracker(roi, None)
    laser = overlay.LaserOverlay(app.primaryScreen())
    control = overlay.ControlWindow(tracker, laser, roi, draw=True)
    control.timer.stop()
    seq = 0

    def show(pose, shift=(0.0, 0.0)):
        nonlocal seq
        seq += 1
        f = pinch_frame(seq, pose, time=clock.now, shift=shift)
        tracker.tip = (f.tip[0] / 121, f.tip[1] / 171)    # 처리 해상도 121x171 영역이 화면 전체라고 본다
        tracker.tip_time, tracker.active = clock.now, f.pointing_tip is not None
        tracker.pinch_frame = f
        for _ in range(2):
            control.tick()
            clock.now += 1 / 60

    for pose in ["point"] * 6 + PEN_DOWN[:12]:     # 처음 몇 프레임은 레이저가 나타나는(페이드 인) 시간
        show(pose)
    assert laser.ring == "armed"
    anchor = (laser.pos.x(), laser.pos.y())
    for pose in PEN_DOWN[12:]:
        show(pose)
    assert control.draw.pen and len(laser.strokes) == 1 and laser.ring == "pen"
    start = laser.strokes[0][0]
    assert (start.x(), start.y()) == anchor
    for i in range(1, 11):                       # 꼬집은 채로 오른쪽으로 이동
        show("pinched", shift=(2.0 * i, 0.0))
    stroke = laser.strokes[0]
    assert len(stroke) > 3 and stroke[-1].x() > start.x() + 0.05 * laser.width()
    first = stroke[1]
    assert abs(first.x() - start.x()) < 0.02 * laser.width()  # 시작에서 튀지 않는다
    show("open", shift=(20.0, 0.0))
    show("open", shift=(20.0, 0.0))
    assert not control.draw.pen
    show("point", shift=(20.0, 0.0))             # 꼬집은 직후에는 한 번 풀어야 주먹 지우기가 된다
    for _ in range(25):
        show("fist", shift=(20.0, 0.0))
    assert laser.strokes == []
    laser.undo_ink()
    assert len(laser.strokes) == 1
    laser.undo_ink()
    assert laser.strokes == []
    img = laser._ink_image()
    assert img.pixelColor(img.width() // 2, img.height() // 2).alpha() == 0


def test_overlay_swipe_sends_key_only_when_allowed(app_env):
    overlay, app, clock, pressed = app_env
    roi = (0, 0, 1, 1)
    tracker = overlay.Tracker(roi, None)
    laser = overlay.LaserOverlay(app.primaryScreen())
    control = overlay.ControlWindow(tracker, laser, roi, swipe_mode="keys")
    control.timer.stop()
    clock.now = 10.0
    tracker.swipe_events.append(("next", 9.95))
    tracker.swipe_events.append(("prev", 9.0))          # 오래된 이벤트
    control.tick()
    laser.enabled = False
    tracker.swipe_events.append(("prev", 10.0))
    control.tick()
    laser.enabled = True
    tracker.swipe_events.append(("prev", 10.0))
    control.tick()
    assert pressed == ["next", "prev"] and control.swipe_count == 2
    mock = overlay.ControlWindow(tracker, laser, roi, swipe_mode="mock")
    mock.timer.stop()
    tracker.swipe_events.append(("next", 10.0))
    mock.tick()
    assert pressed == ["next", "prev"] and mock.swipe_count == 1
