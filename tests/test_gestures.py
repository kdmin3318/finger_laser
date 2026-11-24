import pytest

from hybrid.gestures import FlexClickGesture

LEFT = ("extended", "bent", "bent", "bent")
RIGHT = ("extended", "extended", "bent", "bent")
BENT = ("bent",) * 4


def feed(gesture, states, start, count):
    return [gesture.update(states, start + i * 0.03) for i in range(count)]


@pytest.mark.parametrize("ready,button", [(LEFT, "left"), (RIGHT, "right")])
def test_flexion_clicks_once_until_fingers_extend_again(ready, button):
    gesture = FlexClickGesture()
    assert not any(feed(gesture, ready, 0, 10))
    events = feed(gesture, BENT, 0.3, 40)
    assert [event for event in events if event] == [button]
    feed(gesture, ready, 1.5, 10)
    assert [event for event in feed(gesture, BENT, 1.8, 10) if event] == [button]


def test_right_click_does_not_turn_into_left_when_index_bends_first():
    gesture = FlexClickGesture()
    feed(gesture, RIGHT, 0, 10)
    partial = ("bent", "extended", "bent", "bent")
    assert not any(feed(gesture, partial, 0.3, 3))
    assert [event for event in feed(gesture, BENT, 0.39, 10) if event] == ["right"]


def test_right_click_also_allows_middle_to_bend_first():
    gesture = FlexClickGesture()
    feed(gesture, RIGHT, 0, 10)
    assert not any(feed(gesture, LEFT, 0.3, 3))
    assert [event for event in feed(gesture, BENT, 0.39, 10) if event] == ["right"]


def test_sustained_index_only_pose_switches_preparation_to_left():
    gesture = FlexClickGesture()
    feed(gesture, RIGHT, 0, 10)
    feed(gesture, LEFT, 0.3, 10)
    assert [event for event in feed(gesture, BENT, 0.6, 10) if event] == ["left"]


def test_closed_start_or_brief_preparation_does_not_click():
    gesture = FlexClickGesture()
    assert not any(feed(gesture, BENT, 0, 20))
    assert not any(feed(gesture, LEFT, 0.6, 3))
    assert not any(feed(gesture, BENT, 0.69, 20))


def test_brief_bend_does_not_click():
    gesture = FlexClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert not any(feed(gesture, BENT, 0.3, 3))
    assert not any(feed(gesture, LEFT, 0.39, 10))


@pytest.mark.parametrize("interruption", [None, ("bent", "bent", "extended", "bent")])
def test_hand_loss_or_other_pose_requires_new_preparation(interruption):
    gesture = FlexClickGesture()
    feed(gesture, LEFT, 0, 10)
    gesture.update(interruption, 0.3)
    assert not any(feed(gesture, BENT, 0.33, 20))


def test_time_gap_cannot_complete_old_gesture():
    gesture = FlexClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert not any(feed(gesture, BENT, 1, 20))


def test_repeated_timestamp_cannot_complete_hold():
    gesture = FlexClickGesture()
    for _ in range(100):
        assert gesture.update(LEFT, 0) is None
    assert not any(feed(gesture, BENT, 0.03, 20))


def test_cooldown_blocks_an_immediately_rearmed_click():
    gesture = FlexClickGesture(arm_time=0.03, bend_time=0.03, cooldown=0.45)
    feed(gesture, LEFT, 0, 3)
    assert "left" in feed(gesture, BENT, 0.09, 3)
    feed(gesture, LEFT, 0.18, 3)
    assert not any(feed(gesture, BENT, 0.27, 3))
