import pytest

from hybrid.gestures import GestureState, LockClickGesture

LEFT = ("extended", "bent", "bent", "bent")  # 이동 자세
RIGHT = ("extended", "extended", "bent", "bent")  # 고정/재준비 자세
BENT = ("bent",) * 4
LEFT_CLICK = ("bent", "extended", "bent", "bent")


def feed(gesture, states, start, count):
    return [gesture.update(states, start + i * 0.03, can_lock=True) for i in range(count)]


def locked_gesture():
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert feed(gesture, RIGHT, 0.3, 10)[0] == "lock"
    assert gesture.state == GestureState.LOCKED and gesture.ready
    return gesture


def test_move_bend_never_clicks_and_two_finger_start_locks_after_confirmation():
    gesture = LockClickGesture()
    assert feed(gesture, RIGHT, 0, 10)[0] == "lock"
    assert gesture.holding and gesture.ready
    gesture.reset()
    feed(gesture, LEFT, 0, 10)
    assert not any(feed(gesture, BENT, 0.3, 30))
    assert gesture.phase == "MOVE"


@pytest.mark.parametrize("pose,button,label", [(LEFT_CLICK, "left", "LEFT CLICK"), (LEFT, "right", "RIGHT CLICK")])
def test_single_bend_clicks_once_stays_locked_and_rearms(pose, button, label):
    gesture = locked_gesture()
    events = feed(gesture, pose, 0.6, 30)
    assert [e for e in events if e] == [button]
    assert gesture.holding and gesture.phase == label and not gesture.ready
    # 반대 단일 자세로 바꿔도 양손가락을 펴기 전에는 다른 클릭이 없다.
    assert not any(feed(gesture, LEFT if button == "left" else LEFT_CLICK, 1.5, 10))
    feed(gesture, RIGHT, 1.8, 10)
    assert gesture.ready and gesture.phase == "LOCKED"
    assert [e for e in feed(gesture, pose, 2.1, 20) if e] == [button]


def test_middle_transition_starts_lock_but_requires_confirmed_both():
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert gesture.update(("extended", "transition", "bent", "bent"), 0.3, can_lock=True) == "lock"
    assert gesture.state == GestureState.LOCK_PENDING
    assert not any(feed(gesture, RIGHT, 0.33, 2))
    assert not gesture.ready
    feed(gesture, RIGHT, 0.39, 8)
    assert gesture.ready and gesture.state == GestureState.LOCKED


def test_missing_cursor_position_prevents_lock():
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert gesture.update(RIGHT, 0.3, can_lock=False) is None
    assert gesture.state == GestureState.MOVE


@pytest.mark.parametrize("pose", [BENT, LEFT_CLICK])
def test_incomplete_lock_cannot_click(pose):
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    gesture.update(RIGHT, 0.3, can_lock=True)
    assert [event for event in feed(gesture, pose, 0.33, 15) if event] == ["cancel_lock"]
    assert not gesture.holding


@pytest.mark.parametrize("first", [LEFT, LEFT_CLICK])
@pytest.mark.parametrize("delay_frames", [1, 3, 6])
def test_first_observed_single_bend_clicks_then_both_bend_unlocks(first, delay_frames):
    gesture = locked_gesture()
    button = "right" if first == LEFT else "left"
    assert [e for e in feed(gesture, first, 0.6, delay_frames) if e] == [button]
    events = feed(gesture, BENT, 0.6 + delay_frames * 0.03, 15)
    assert [e for e in events if e] == ["unlock"]
    assert gesture.phase == "UNLOCK" and not gesture.holding
    feed(gesture, RIGHT, 1.3, 8)
    assert gesture.phase == "UNLOCK"
    feed(gesture, LEFT, 1.6, 8)
    assert gesture.phase == "MOVE"


@pytest.mark.parametrize("transition,pose,button", [
    (("transition", "extended", "bent", "bent"), LEFT_CLICK, "left"),
    (("extended", "transition", "bent", "bent"), LEFT, "right"),
])
def test_click_can_pass_through_target_finger_transition(transition, pose, button):
    gesture = locked_gesture()
    assert not any(feed(gesture, transition, 0.6, 5))
    assert [e for e in feed(gesture, pose, 0.75, 15) if e] == [button]


def test_transition_without_bent_does_not_click_or_consume_readiness():
    gesture = locked_gesture()
    assert not any(feed(gesture, ("transition", "extended", "bent", "bent"), 0.6, 4))
    assert gesture.update(("transition", "transition", "bent", "bent"), 0.72) is None
    assert gesture.holding and gesture.ready
    assert gesture.update(LEFT_CLICK, 0.75) == "left"


@pytest.mark.parametrize("missing", [None, ("transition",) * 4])
def test_missing_or_ambiguous_observation_keeps_lock_and_cancels_click(missing):
    gesture = locked_gesture()
    feed(gesture, LEFT_CLICK, 0.6, 4)
    gesture.update(missing, 0.72)
    assert not any(feed(gesture, LEFT_CLICK, 0.75, 15))
    assert gesture.holding
    feed(gesture, RIGHT, 1.2, 10)
    assert "left" in feed(gesture, LEFT_CLICK, 1.5, 12)


def test_duplicate_and_gap_cannot_confirm_click():
    gesture = locked_gesture()
    assert gesture.update(LEFT_CLICK, 0.6) == "left"
    for _ in range(100):
        assert gesture.update(LEFT_CLICK, 0.6) is None
    assert gesture.update(LEFT_CLICK, 1.0) is None
    assert not any(feed(gesture, LEFT_CLICK, 1.03, 15))
    assert gesture.holding and not gesture.ready


def test_brief_both_bend_requires_new_preparation_without_unlock_or_click():
    gesture = locked_gesture()
    feed(gesture, BENT, 0.6, 2)
    assert not any(feed(gesture, LEFT_CLICK, 0.66, 20))
    assert gesture.holding and not gesture.ready


@pytest.mark.parametrize("finger,pose,button", [(0, LEFT_CLICK, "left"), (1, LEFT, "right")])
def test_single_target_transition_noise_does_not_restart_click_confirmation_forever(finger, pose, button):
    gesture = locked_gesture()
    noisy = list(pose)
    noisy[finger] = "transition"
    events = []
    for i in range(24):
        events.append(gesture.update(tuple(noisy) if i % 3 == 2 else pose, 0.6 + i * 0.03))
    assert [e for e in events if e] == [button]
    assert gesture.holding and not gesture.ready


def test_long_transition_does_not_delay_the_first_actual_bent_click():
    gesture = locked_gesture()
    assert not any(feed(gesture, ("transition", "extended", "bent", "bent"), 0.6, 12))
    assert gesture.update(LEFT_CLICK, 0.96) == "left"
    assert not any(feed(gesture, LEFT_CLICK, 0.99, 8))


def test_unlock_requires_stable_move_pose_and_does_not_resume_on_single_frame():
    gesture = locked_gesture()
    assert "unlock" in feed(gesture, BENT, 0.6, 10)
    feed(gesture, LEFT, 0.9, 2)
    assert gesture.phase == "UNLOCK"
    feed(gesture, RIGHT, 0.96, 3)
    assert gesture.phase == "UNLOCK"
    feed(gesture, LEFT, 1.05, 3)
    assert gesture.phase == "UNLOCK"
    feed(gesture, LEFT, 1.14, 4)
    assert gesture.phase == "MOVE"


def test_lock_can_confirm_and_rearm_on_stable_nearly_straight_observations():
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    assert gesture.update(("extended", "transition", "bent", "bent"), 0.3, can_lock=True) == "lock"
    near = ("transition", "transition", "bent", "bent")
    for i in range(10):
        gesture.update(near, 0.33 + i * 0.03, metrics=((140, 1.05), (139, 1.05)))
    assert gesture.state == GestureState.LOCKED and gesture.ready
    assert "left" in feed(gesture, LEFT_CLICK, 0.63, 10)
    for i in range(10):
        gesture.update(near, 0.93 + i * 0.03, metrics=((140, 1.05), (139, 1.05)))
    assert gesture.ready
    assert "right" in feed(gesture, LEFT, 1.23, 10)


def test_unconfirmed_lock_times_out_and_recovers_with_partially_folded_middle():
    gesture = LockClickGesture()
    feed(gesture, LEFT, 0, 10)
    transition = ("extended", "transition", "bent", "bent")
    assert gesture.update(transition, 0.3, can_lock=True) == "lock"
    events = feed(gesture, transition, 0.33, 29)
    assert "cancel_lock" in events
    feed(gesture, transition, 1.20, 10)
    assert gesture.state == GestureState.MOVE and not gesture.holding


def test_both_bent_unlock_has_priority_over_partial_companion_click_correction():
    gesture = locked_gesture()
    events = [gesture.update(BENT, 0.6 + i * 0.03,
                            metrics=((108, 1.09), (115, 1.18))) for i in range(14)]
    assert [event for event in events if event] == ["unlock"]
    assert gesture.state == GestureState.UNLOCK
    feed(gesture, ("extended", "transition", "bent", "bent"), 1.02, 10)
    assert gesture.state == GestureState.MOVE


def test_deep_simultaneous_bend_cancels_click_and_unlock_stays_pending():
    gesture = locked_gesture()
    feed(gesture, ("transition", "extended", "bent", "bent"), 0.6, 3)
    assert gesture.update(BENT, 0.69, metrics=((85, 1.0), (89, 1.13))) is None
    assert gesture.state == GestureState.UNLOCK_PENDING
    events = [gesture.update(BENT, 0.72 + i * 0.03,
                            metrics=((108, 1.09), (115, 1.18))) for i in range(14)]
    assert [event for event in events if event] == ["unlock"]
