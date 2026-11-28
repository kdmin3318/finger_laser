"""실제 손 녹화에서 뽑은 프레임별 검출 결과로 제스처 판정을 확인한다(합성 손 모양만으로는 놓쳤던 부분).

tests/fixtures/real_hand_20261126.json 은 진단 녹화(apps.diag)를 검출기에 통과시킨 결과이며 영상은 없다.
녹화한 사람은 가리키기 -> 꼬집기 3번 -> 손 펴고 왼쪽으로 쓸기 3번 -> 주먹 순서로 움직였다.
"""
import json
from pathlib import Path

import pytest

from apps.settings import pinch_close_ratio
from pointer.draw import DrawGesture
from pointer.pinch import PinchFrame
from pointer.swipe import SwipeFrame, SwipeGesture

DATA = json.loads((Path(__file__).parent / "fixtures" / "real_hand_20261126.json").read_text(encoding="utf-8"))


def run(close=None):
    swipe, draw = SwipeGesture(), DrawGesture()
    if close is not None:
        draw.pinch.CLOSE = close
    events = []
    for seq, t, fingers, is_open, active, palm, tip, dot in DATA["frames"]:
        palm, tip, dot = (None if v is None else tuple(v) for v in (palm, tip, dot))
        swiped = swipe.update(SwipeFrame(seq, t, palm, fingers, DATA["width"], bool(is_open)))
        frame = PinchFrame(seq, t, palm, tip if active else None, None, fingers, tip, bool(is_open))
        event = draw.update(frame, t, dot, True)
        events += [(t, name) for name in (swiped, event[0] if event else None) if name]
    return events


def test_recorded_session_gives_exactly_the_gestures_performed():
    events = run()
    assert [name for _, name in events] == ["down", "up"] * 3 + ["next"] * 3 + ["erase"]
    times = [t for t, _ in events]
    assert all(6.0 < t < 15.0 for t in times[:6])          # 꼬집기 구간
    assert all(15.0 < t < 18.5 for t in times[6:9])        # 스와이프 구간(되돌리는 움직임은 넘기지 않는다)
    assert 18.5 < times[9] < 20.0                          # 주먹 0.6초 유지


@pytest.mark.parametrize("sensitivity", [1, 10])
def test_pinch_sensitivity_range_keeps_the_recorded_pinches(sensitivity):
    names = [name for _, name in run(pinch_close_ratio(sensitivity))]
    assert names.count("down") == 3 and names.count("erase") == 1
