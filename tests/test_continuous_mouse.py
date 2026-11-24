import math

import pytest

from hybrid.motion import CursorMotion
from hybrid.tracking import TrackingSample
from tests.test_gestures import BENT, LEFT, RIGHT
from tests.test_mouse import feed, setup_controller


def metrics(index=180, middle=180):
    return ((index, 1.8), (middle, 1.8), (50, 0.9), (50, 0.9))


@pytest.mark.parametrize("pose,finger,button,bent", [(LEFT, 0, "left", BENT), (RIGHT, 1, "right", LEFT)])
def test_early_bend_freezes_before_moving_even_while_category_is_extended(pose, finger, button, bent):
    controller, backend, now = setup_controller()
    for i in range(10):
        now[0] = i * 0.03
        controller.update(TrackingSample(now[0], (0.5, 0.5), pose, metrics=metrics()))
    anchor = controller.output_position
    now[0] = 0.3
    measured = metrics(index=160) if finger == 0 else metrics(middle=160)
    controller.update(TrackingSample(0.3, (0.8, 0.8), pose, metrics=measured))
    assert controller.gesture.phase == "bending"
    assert controller.output_position == anchor
    feed(controller, now, bent, 0.33, 20, tip=(0.9, 0.9))
    assert controller.output_position == controller.last_click_position == anchor
    assert controller.click_counts[button] == 1
    backend.click.assert_called_once_with(button)


def test_resume_after_click_is_bounded_without_filter_reset():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, BENT, 0.3, 10)
    positions = [controller.output_position]
    for i in range(30):
        now[0] = 0.6 + i * 0.016
        controller.update((now[0], (0.9, 0.8), LEFT))
        positions.append(controller.output_position)
    deltas = [math.dist(a, b) for a, b in zip(positions, positions[1:])]
    assert max(deltas) <= 40  # 2400px/s, 16ms 간격과 정수 반올림 오차
    assert positions[-1] == pytest.approx((900, 640), abs=1)
    backend.click.assert_called_once_with("left")


def test_ui_ticks_interpolate_without_new_camera_samples():
    controller, backend, now = setup_controller()
    controller.update((0, (0.5, 0.5), LEFT))
    now[0] = 0.03
    sample = (0.03, (0.53, 0.5), LEFT)
    controller.update(sample)
    now[0] = 0.045
    controller.update(sample)
    assert 500 < controller.output_position[0] < 530
    now[0] = 0.06
    controller.update(sample)
    assert controller.output_position == (530, 400)
    backend.click.assert_not_called()


def test_brief_ambiguous_index_pose_keeps_moving_but_cancels_click_preparation():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    uncertain = ("transition", "bent", "bent", "bent")
    feed(controller, now, uncertain, 0.3, 3, tip=(0.6, 0.5))
    assert controller.output_position[0] > 500
    assert not controller.gesture.frozen
    feed(controller, now, BENT, 0.39, 10)
    backend.click.assert_not_called()


def test_ambiguous_angle_does_not_stop_a_valid_landmark_position():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, ("transition", "bent", "bent", "bent"), 0.3, 10, tip=(0.6, 0.5))
    position = controller.position
    assert controller.tracking_state == "tracking"
    assert position is not None
    feed(controller, now, ("transition", "bent", "bent", "bent"), 0.6, 10, tip=(0.9, 0.5))
    assert controller.position[0] > position[0]
    backend.click.assert_not_called()


def test_brief_dropout_preserves_position_and_real_loss_requires_new_preparation():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    now[0] = 0.3
    controller.update((0.3, None, None))
    assert controller.tracking_state == "coasting"
    assert controller.position == (500, 400)
    now[0] = 0.7
    controller.update((0.7, None, None))
    assert controller.tracking_state == "lost"
    assert controller.position == (500, 400)
    feed(controller, now, BENT, 0.73, 10)
    backend.click.assert_not_called()
    now[0] = 1.03
    controller.update((1.03, (0.9, 0.8), LEFT))
    assert math.dist(controller.position, (500, 400)) <= 1


def test_aligned_classic_fallback_moves_without_enabling_clicks():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    sample = TrackingSample(0.3, (0.53, 0.5), None, "classic", "coasting")
    now[0] = 0.3
    controller.update(sample)
    now[0] = 0.33
    controller.update(sample)
    assert controller.output_position[0] == 530
    feed(controller, now, BENT, 0.36, 10)
    backend.click.assert_not_called()


def test_dropout_during_bend_cancels_pending_click_and_holds_anchor():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    feed(controller, now, BENT, 0.3, 2)
    now[0] = 0.36
    controller.update(TrackingSample(0.36, (0.7, 0.7), None, "classic", "coasting"))
    feed(controller, now, BENT, 0.39, 10, tip=(0.8, 0.8))
    assert controller.output_position == (500, 400)
    backend.click.assert_not_called()


def test_motion_fills_one_frame_without_long_smoothing_tail():
    motion = CursorMotion()
    motion.aim((0, 0), 0, 0)
    motion.aim((30, 0), 0.03, 0.03)
    assert motion.render(0.045) == pytest.approx((15, 0))
    assert motion.render(0.06) == pytest.approx((30, 0))


def test_release_does_not_require_exact_old_joint_angle():
    controller, backend, now = setup_controller()
    for i in range(10):
        now[0] = i * 0.03
        controller.update(TrackingSample(now[0], (0.5, 0.5), LEFT, metrics=metrics()))
    feed(controller, now, BENT, 0.3, 10)
    for i in range(20):
        now[0] = 0.6 + i * 0.03
        controller.update(TrackingSample(now[0], (0.6, 0.5), LEFT, metrics=metrics(index=155)))
    assert not controller.gesture.frozen
    assert controller.output_position == (600, 400)
    backend.click.assert_called_once_with("left")


@pytest.mark.parametrize("pose,bend", [(LEFT, BENT), (RIGHT, LEFT)])
def test_uncertainty_during_bend_keeps_lock_and_cannot_change_click_mode(pose, bend):
    controller, backend, now = setup_controller()
    feed(controller, now, pose, 0, 10)
    feed(controller, now, bend, 0.3, 2, tip=(0.8, 0.8))
    uncertain = (bend[0], bend[1], "transition", "bent")
    feed(controller, now, uncertain, 0.36, 3, tip=(0.9, 0.9))
    feed(controller, now, bend, 0.45, 15, tip=(0.9, 0.9))
    assert controller.output_position == (500, 400)
    backend.click.assert_not_called()
    feed(controller, now, pose, 0.9, 10, tip=(0.6, 0.5))
    assert controller.output_position[0] > 500


def test_freeze_uses_last_displayed_interpolated_position_without_backward_jump():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    sample = (0.3, (0.53, 0.5), LEFT)
    now[0] = 0.3
    controller.update(sample)
    now[0] = 0.315
    controller.update(sample)
    anchor = controller.output_position
    assert 500 < anchor[0] < 530
    feed(controller, now, BENT, 0.33, 10, tip=(0.9, 0.9))
    assert controller.output_position == controller.last_click_position == anchor


def test_real_loss_clears_old_click_mode_before_new_hand_acquisition():
    controller, backend, now = setup_controller()
    feed(controller, now, RIGHT, 0, 10)
    feed(controller, now, LEFT, 0.3, 2)
    now[0] = 0.7
    controller.update((0.7, None, None))
    assert controller.tracking_state == "lost"
    feed(controller, now, LEFT, 0.73, 10, tip=(0.6, 0.5))
    assert controller.output_position[0] > 500
    backend.click.assert_not_called()


def test_click_dispatch_reasserts_anchor_even_if_another_input_moved_os_cursor():
    controller, backend, now = setup_controller()
    os_position, clicked_at = [None], []
    backend.move_to.side_effect = lambda x, y: os_position.__setitem__(0, (x, y))
    backend.click.side_effect = lambda button: clicked_at.append((button, os_position[0]))
    feed(controller, now, LEFT, 0, 10)
    os_position[0] = (1200, 700)
    feed(controller, now, BENT, 0.3, 10)
    assert clicked_at == [("left", (500, 400))]


def test_verified_classic_fallback_can_move_longer_without_rearming_clicks():
    controller, backend, now = setup_controller()
    feed(controller, now, LEFT, 0, 10)
    for i in range(40):
        now[0] = 0.3 + i * 0.03
        controller.update(TrackingSample(now[0], (0.5 + i * 0.005, 0.5), None,
                                         "classic", "fallback"))
    assert controller.output_position[0] > 600
    assert controller.tracking_state == "fallback"
    feed(controller, now, BENT, 1.5, 10)
    backend.click.assert_not_called()


def test_normal_fast_motion_is_not_subject_to_click_recovery_speed_cap():
    motion = CursorMotion()
    motion.aim((0, 0), 0, 0)
    motion.aim((400, 0), 0.03, 0.03)
    assert motion.render(0.06) == pytest.approx((400, 0))
    motion.stop(0.07)
    motion.aim((1000, 0), 0.08, 0.08)
    assert motion.render(0.096)[0] - 400 <= 40
