"""실제 기록에서 확인한 동반 굽힘을 반올림한 계측값으로 회귀 검증한다."""
import pytest

from hybrid.tracking import TrackingSample
from tests.test_gestures import BENT, LEFT, LEFT_CLICK, RIGHT
from tests.test_mouse import feed, lock_controller, setup_controller


@pytest.mark.parametrize("button", ["left", "right"])
def test_two_bent_observations_cancel_single_click_even_with_partial_companion_lengths(button):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    # 두 손가락 bent를 동반 굽힘 보완으로 클릭 처리하던 이전 기록이다.
    # 명시적인 두 손가락 접기 해제가 단일 클릭보다 우선한다.
    rows = [
        (0.000, (116.28, 1.14), (168.16, 1.35), ("transition", "extended")),
        (0.054, (89.08, 1.03), (103.20, 1.13), ("bent", "bent")),
        (0.110, (94.36, 1.08), (104.25, 1.10), ("bent", "bent")),
        (0.162, (107.03, 1.13), (121.13, 1.19), ("bent", "bent")),
        (0.217, (106.96, 1.13), (123.18, 1.19), ("bent", "bent")),
    ]
    for dt, target, companion, states in rows:
        if button == "right":
            target, companion, states = companion, target, states[::-1]
        now[0] = 0.6 + dt
        controller.update(TrackingSample(now[0], (0.8, 0.85), (*states, "bent", "bent"),
                                         metrics=(target, companion, (60, 0.9), (60, 0.9))))
        assert controller.output_position == controller.click_anchor == (500, 400)
    assert controller.gesture.state.name == "UNLOCK_PENDING"
    feed(controller, now, BENT, 0.86, 10)
    assert not controller.gesture.holding and controller.click_anchor is None
    assert controller.last_click_position is None
    backend.click.assert_not_called()


@pytest.mark.parametrize("first,metrics", [
    (("transition", "extended", "bent", "bent"), ((120, 1.14), (170, 1.35), (60, 0.9), (60, 0.9))),
    (("extended", "transition", "bent", "bent"), ((170, 1.35), (120, 1.14), (60, 0.9), (60, 0.9))),
])
def test_real_two_finger_fold_still_cancels_pending_click_and_unlocks(first, metrics):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    for i in range(4):
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(now[0], (0.8, 0.8), first, metrics=metrics))
    for i in range(14):
        now[0] = 0.72 + i * 0.03
        controller.update(TrackingSample(now[0], (0.9, 0.9), BENT,
            metrics=((90, 0.9), (95, 0.9), (60, 0.9), (60, 0.9))))
    assert controller.gesture.phase == "UNLOCK" and controller.click_anchor is None
    assert controller.output_position == (500, 400)
    backend.click.assert_not_called()


@pytest.mark.parametrize("middle", [None, (float("nan"), 1.3)])
def test_unknown_companion_measurement_does_not_generate_a_click(middle):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    for i in range(15):
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(now[0], (0.8, 0.8), ("bent", "transition", "bent", "bent"),
            metrics=((95, 1.0), middle, (60, 0.9), (60, 0.9))))
    assert controller.gesture.holding and controller.output_position == (500, 400)
    backend.click.assert_not_called()


def test_partial_bends_cannot_create_a_click_in_move_mode():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    for i in range(15):
        now[0] = 0.3 + i * 0.03
        controller.update(TrackingSample(now[0], (0.7, 0.7), ("transition", "extended", "bent", "bent"),
            metrics=((120, 1.14), (170, 1.35), (60, 0.9), (60, 0.9))))
    assert not controller.gesture.holding
    backend.click.assert_not_called()


@pytest.mark.parametrize("button", ["left", "right"])
def test_transition_metrics_never_predict_click_but_first_actual_bent_clicks(button):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    for i in range(10):
        states = ("transition", "extended")
        metrics = ((120, 1.14), (170, 1.35))
        if button == "right":
            states, metrics = states[::-1], metrics[::-1]
        now[0] = .6 + i * .03
        controller.update(TrackingSample(now[0], (.8, .8), (*states, "bent", "bent"),
            metrics=(*metrics, (60, .9), (60, .9))))
    backend.click.assert_not_called()
    now[0] = .9
    controller.update((.9, (.8, .8), LEFT_CLICK if button == "left" else LEFT))
    backend.click.assert_called_once_with(button)
    assert controller.last_click_position == controller.output_position == (500, 400)


@pytest.mark.parametrize("button", ["left", "right"])
@pytest.mark.parametrize("target", [(100, 1.0), (110, 1.20), (150, 1.01)])
def test_confirmed_bent_target_clicks_when_companion_fluctuates_near_extended(button, target):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    anchor = controller.click_anchor
    for i in range(16):
        # 유효한 펴짐/경계값을 번갈아 관측한다. ratio 1.10 미만도 실제 펴짐이다.
        companion = (150, 1.07) if i % 2 == 0 else (132, 1.07)
        states = ("bent", "extended" if i % 2 == 0 else "transition")
        metrics = (target, companion)
        if button == "right":
            states, metrics = states[::-1], metrics[::-1]
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(now[0], (0.9, 0.95), (*states, "bent", "bent"),
                                        metrics=(*metrics, (60, 0.9), (60, 0.9))))
        assert controller.output_position == anchor
    backend.click.assert_called_once_with(button)
    assert controller.last_click_position == anchor


@pytest.mark.parametrize("button", ["left", "right"])
def test_bent_click_does_not_wait_for_valid_companion_transition_to_become_extended(button):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    for i in range(14):
        states = ("bent", "transition")
        metrics = ((100, 1.0), (124, 1.05))
        if button == "right":
            states, metrics = states[::-1], metrics[::-1]
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(now[0], (0.9, 0.95), (*states, "bent", "bent"),
                                        metrics=(*metrics, (60, 0.9), (60, 0.9))))
    backend.click.assert_called_once_with(button)


@pytest.mark.parametrize("invalid", ["missing_landmarks", "stale", "invalid_raw", "missing_metrics"])
def test_pose_only_path_cannot_bypass_missing_or_invalid_hand_observations(invalid):
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    for i in range(16):
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(
            now[0] - (0.3 if invalid == "stale" else 0), (0.5, 0.5), LEFT_CLICK,
            source="held", status="coasting" if invalid == "missing_landmarks" else "pose_only",
            metrics=None if invalid == "missing_metrics" else ((95, 1.0), (160, 1.3), (60, 0.9), (60, 0.9)),
            raw_mediapipe=None if invalid == "invalid_raw" else (0.8, 0.8),
            rejection="missing_landmarks" if invalid == "missing_landmarks" else "isolated_tip_jump"))
    backend.click.assert_not_called()
    assert controller.output_position == controller.click_anchor == (500, 400)


def test_valid_pose_without_valid_cursor_cannot_start_lock_or_move_in_move_mode():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    before = controller.output_position
    for i in range(16):
        now[0] = 0.3 + i * 0.03
        controller.update(TrackingSample(now[0], (0.9, 0.9), RIGHT,
            source="held", status="pose_only", metrics=((160, 1.3), (160, 1.3), (60, 0.9), (60, 0.9)),
            raw_mediapipe=(0.9, 0.9), rejection="isolated_tip_jump"))
    assert not controller.gesture.holding and controller.click_anchor is None
    assert controller.output_position == before
    backend.click.assert_not_called()
