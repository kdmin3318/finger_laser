import math

import pytest

from hybrid.tracking import IndexTracker, finger_states


@pytest.mark.parametrize("rotation", [0, 0.7, 1.57, 3.14])
@pytest.mark.parametrize("aspect", [1, 16 / 9])
def test_finger_states_are_rotation_and_aspect_independent(rotation, aspect):
    points = [(0, 0, 0)] * 21
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        points[mcp] = (0, -1, 0)
        points[pip] = (0, -2, 0)
        points[tip] = (0, -3 if tip == 8 else -0.8, 0)
    c, s = math.cos(rotation), math.sin(rotation)
    points = [((x * c - y * s) / aspect, x * s + y * c, z) for x, y, z in points]
    assert finger_states(points, aspect) == ("extended", "bent", "bent", "bent")


def test_degenerate_joints_do_not_count_as_flexion():
    assert finger_states([(0, 0, 0)] * 21) == ("transition",) * 4


def test_single_spike_is_rejected_but_new_stable_position_is_accepted():
    tracker = IndexTracker()
    assert tracker.update((0.7, 0.3), 0) == (0.7, 0.3)
    assert tracker.update((0.95, 0.8), 0.03) is None
    assert tracker.update((0.71, 0.31), 0.06) == (0.71, 0.31)
    assert tracker.update((0.95, 0.8), 0.09) is None
    assert tracker.update((0.96, 0.81), 0.12) == (0.96, 0.81)


@pytest.mark.parametrize("timestamp", [0.5, -1])
def test_time_gap_or_clock_reset_accepts_new_position(timestamp):
    tracker = IndexTracker()
    tracker.update((0.2, 0.2), 0)
    assert tracker.update((0.8, 0.8), timestamp) == (0.8, 0.8)


def test_loss_resets_jump_history():
    tracker = IndexTracker()
    tracker.update((0.2, 0.2), 0)
    assert tracker.update(None, 0.01) is None
    assert tracker.update((0.8, 0.8), 0.03) == (0.8, 0.8)
