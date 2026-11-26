import math

import pytest

from hybrid.motion import CursorMotion
from hybrid.tracking import TrackingSample
from tests.test_gestures import BENT, LEFT, RIGHT, LEFT_CLICK
from tests.test_mouse import feed, lock_controller, setup_controller


def test_motion_responds_in_same_frame_then_fills_ui_ticks_smoothly():
    motion = CursorMotion()
    motion.aim((0, 0), 0, 0)
    motion.aim((30, 0), 0.03, 0.03)
    initial = motion.render(0.03)[0]
    assert 15 < initial < 30
    assert initial < motion.render(0.045)[0] < 30
    for t in (0.06, 0.075, 0.09, 0.105, 0.12, 0.15):
        motion.render(t)
    assert motion.position == pytest.approx((30, 0), abs=0.5)


def test_normal_fast_motion_is_not_subject_to_recovery_speed_cap():
    motion = CursorMotion()
    motion.aim((0, 0), 0, 0)
    motion.aim((400, 0), 0.03, 0.03)
    assert motion.render(0.03)[0] > 300
    assert motion.render(0.06) == pytest.approx((400, 0), abs=3)
    motion.stop(0.07)
    motion.aim((1000, 0), 0.08, 0.08)
    assert motion.render(0.096)[0] - 400 <= 40


def test_direct_fingertip_coordinates_match_immediately_after_recovery():
    motion = CursorMotion(direct=True)
    motion.aim((100, 120), 0, 0)
    motion.stop(0.03)
    motion.aim((1200, 750), 0.06, 0.06)
    assert motion.render(0.06) == (1200, 750)
    assert not motion.recovering and not motion.resume_pending


def test_direct_tracking_restores_external_mouse_motion_even_when_finger_is_stationary():
    controller, backend, now = setup_controller()
    controller.motion.direct = True
    cursor = [None]
    backend.move_to.side_effect = lambda x, y: cursor.__setitem__(0, (x, y))
    feed(controller, now, LEFT, 0, 10)
    cursor[0] = (1, 1)
    now[0] = .3
    controller.update((.3, (.5, .5), LEFT))
    assert cursor[0] == controller.output_position == (500, 400)
    now[0] = .31
    controller.update((.3, (.5, .5), LEFT))
    assert cursor[0] == (500, 400)
    now[0] = 1
    controller.update((1, None, None))
    backend.move_to.reset_mock()
    now[0] = 1.1
    controller.update((1.1, None, None))
    backend.move_to.assert_not_called()  # 손이 없으면 커서를 계속 끌어오지 않는다.


def test_direct_fingertip_recovery_and_unlock_keep_cursor_on_current_landmark():
    controller, backend, now = setup_controller()
    controller.motion.direct = True
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    controller.update((0.3, None, None))
    now[0] = 0.33
    controller.update((0.33, (0.9, 0.8), LEFT))
    assert controller.output_position == (900, 640)
    feed(controller, now, RIGHT, 0.36, 10)
    anchor = controller.click_anchor
    feed(controller, now, LEFT_CLICK, 0.66, 10, tip=(0.2, 0.2))
    assert controller.output_position == anchor
    feed(controller, now, BENT, 0.96, 10)
    feed(controller, now, LEFT, 1.26, 10, tip=(0.1, 0.2))
    assert controller.output_position == (100, 160)
    backend.click.assert_called_once_with("left")


def test_ui_ticks_fill_motion_without_waiting_for_next_camera_sample():
    controller, backend, now = setup_controller()
    controller.update((0, (0.5, 0.5), LEFT))
    now[0] = 0.03
    sample = (0.03, (0.53, 0.5), LEFT)
    controller.update(sample)
    initial = controller.output_position[0]
    assert 500 < initial < 530
    now[0] = 0.045
    controller.update(sample)
    assert initial < controller.output_position[0] < 530
    for t in (0.06, 0.075, 0.09, 0.105, 0.12):
        now[0] = t
        controller.update(sample)
    assert controller.output_position == (530, 400)
    backend.click.assert_not_called()


def test_ambiguous_index_angle_does_not_interrupt_valid_move_position():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, ("transition", "bent", "bent", "bent"), 0.3, 10, tip=(0.6, 0.5))
    assert controller.tracking_state == "tracking"
    assert controller.output_position == (600, 400)
    feed(controller, now, ("transition", "bent", "bent", "bent"), 0.6, 10, tip=(0.9, 0.5))
    assert controller.output_position == (900, 400)
    backend.click.assert_not_called()


def test_middle_raise_captures_last_stable_display_before_raising_frame():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    controller.update((0.3, (0.9, 0.9), ("extended", "transition", "bent", "bent")))
    assert controller.click_anchor == controller.output_position == (500, 400)
    feed(controller, now, RIGHT, 0.33, 10, tip=(0.95, 0.95))
    assert controller.output_position == (500, 400)


def test_unlock_resume_is_bounded_and_no_click_is_emitted():
    controller, backend, now = setup_controller()
    lock_controller(controller, now)
    feed(controller, now, BENT, 0.6, 10, tip=(0.9, 0.9))
    assert controller.gesture.phase == "UNLOCK" and controller.click_anchor is None
    positions = [controller.output_position]
    for i in range(40):
        now[0] = 0.9 + i * 0.016
        controller.update((now[0], (0.9, 0.8), LEFT))
        positions.append(controller.output_position)
    assert max(math.dist(a, b) for a, b in zip(positions, positions[1:])) <= 40
    assert positions[-1] == (900, 640)
    backend.click.assert_not_called()


def test_short_missing_move_holds_position_then_resumes_without_jump():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    controller.update((0.3, None, None))
    assert controller.output_position == (500, 400)
    assert controller.tracking_state == "coasting"
    feed(controller, now, LEFT, 0.33, 10, tip=(0.6, 0.5))
    assert controller.output_position == (600, 400)
    backend.click.assert_not_called()


def test_verified_classic_fallback_moves_without_rearming_clicks():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    for i in range(40):
        now[0] = 0.3 + i * 0.03
        sample = TrackingSample(now[0], (0.5 + i * 0.005, 0.5), None, "classic", "fallback")
        controller.update(sample)
        now[0] += 0.015
        controller.update(sample)
    assert controller.output_position[0] > 680
    assert controller.tracking_state == "fallback"
    backend.click.assert_not_called()
    feed(controller, now, RIGHT, 1.5, 10)
    feed(controller, now, LEFT_CLICK, 1.8, 10)
    backend.click.assert_called_once_with("left")  # 새 유효 두 손가락 관측으로 다시 준비한 뒤 클릭


def test_slow_but_fresh_inference_is_usable_for_move_not_a_false_loss():
    controller, backend, now = setup_controller()
    for i in range(10):
        timestamp = i * 0.03
        now[0] = timestamp + 0.18
        controller.update(TrackingSample(timestamp, (0.5 + i * 0.01, 0.5), LEFT))
    assert controller.tracking_state == "tracking"
    assert controller.output_position[0] > 550
    now[0] += 0.3
    controller.update(TrackingSample(timestamp, (0.9, 0.9), LEFT))
    assert controller.tracking_state == "lost"


def test_real_move_loss_allows_new_confirmed_two_finger_lock_without_inventing_clicks():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 1.0
    controller.update((1.0, None, None))
    assert controller.tracking_state == "lost"
    feed(controller, now, RIGHT, 1.03, 10)
    assert controller.gesture.holding and controller.gesture.ready
    backend.click.assert_not_called()
    feed(controller, now, LEFT_CLICK, 1.33, 10)
    backend.click.assert_called_once_with("left")


def test_move_ignores_legacy_bend_prediction_metrics():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    for i in range(10):
        now[0] = 0.3 + i * 0.03
        controller.update(TrackingSample(now[0], (0.5 + i * 0.01, 0.6), LEFT,
            metrics=((160 - i * 5, 1.3 - i * 0.03), (60, 0.9), (60, 0.9), (60, 0.9))))
    assert controller.output_position[0] > 550
    assert not controller.gesture.holding
    backend.click.assert_not_called()


def test_future_sample_does_not_poison_following_valid_move_timestamps():
    controller, backend, now = setup_controller()
    now[0] = 1
    controller.update((2, (0.9, 0.9), LEFT))
    assert controller.rejection_reason == "future_sample"
    controller.update((1, (0.5, 0.5), LEFT))
    assert controller.output_position == (500, 400)
    assert controller.rejection_reason is None


def test_pointer_uses_actual_index_landmark_without_fusion_offset_or_frame_delay():
    controller, backend, now = setup_controller()
    reference, _, reference_now = setup_controller()
    for i in range(8):
        now[0] = i * 0.03
        tip = (0.5 + i * 0.01, 0.4 + i * 0.01)
        reference_now[0] = now[0]
        reference.update((now[0], tip, LEFT))
        controller.update(TrackingSample(now[0], (tip[0] + 0.012, tip[1] + 0.01), LEFT,
                                         source="fused", raw_mediapipe=tip))
        assert controller.output_position == reference.output_position
        if i > 0:
            assert controller.output_position[0] > previous
        previous = controller.output_position[0]
        backend.move_to.assert_called_with(*controller.output_position)


@pytest.mark.parametrize("source,status,raw", [("classic", "fallback", (0.8, 0.8)),
    ("held", "coasting", (0.8, 0.8)), ("fused", "tracked", (float("nan"), 0.5))])
def test_unverified_raw_landmark_does_not_replace_held_or_fallback_position(source, status, raw):
    sample = TrackingSample(0, (0.5, 0.5), LEFT, source, status, raw_mediapipe=raw)
    assert sample.pointer_tip == (0.5, 0.5)


def test_stationary_hand_jitter_is_reduced_without_losing_final_position():
    motion = CursorMotion()
    motion.aim((500, 400), 0, 0)
    errors = []
    for i in range(1, 81):
        t = i * 0.03
        motion.aim((500 + (6 if i % 2 else -6), 400), t, t)
        position = motion.render(t + 0.015)
        if i > 20:
            errors.append(position[0] - 500)
    rms = math.sqrt(sum(e * e for e in errors) / len(errors))
    assert rms < 6 * 0.65  # 6px 진동의 RMS를 35% 이상 줄인다.
    for i in range(81, 101):
        t = i * 0.03
        motion.aim((500, 400), t, t)
        motion.render(t + 0.015)
    assert motion.position == (500, 400)


def test_middle_out_of_camera_is_not_mistaken_for_lock_gesture():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    for i in range(10):
        now[0] = 0.3 + i * 0.03
        controller.update(TrackingSample(now[0], (0.6 + i * 0.01, 0.7),
            ("extended", "transition", "bent", "bent"), source="mediapipe",
            metrics=((175, 1.3), None, (60, 0.9), (60, 0.9))))
        assert not controller.gesture.holding
        assert controller.tracking_state == "tracking"
    assert controller.output_position[0] > 650
    backend.click.assert_not_called()


def test_middle_disappearing_during_lock_entry_does_not_trap_visible_index():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    controller.update(TrackingSample(0.3, (0.5, 0.5), ("extended", "transition", "bent", "bent"),
                                     metrics=((175, 1.3), (135, 1.1), (60, 0.9), (60, 0.9))))
    assert controller.gesture.holding and not controller.gesture.ready
    for i in range(12):
        now[0] = 0.33 + i * 0.03
        controller.update(TrackingSample(now[0], (0.7, 0.7), ("extended", "transition", "bent", "bent"),
                                         metrics=((175, 1.3), None, (60, 0.9), (60, 0.9))))
    assert not controller.gesture.holding and controller.click_anchor is None
    assert controller.output_position == (700, 560)
    backend.click.assert_not_called()
