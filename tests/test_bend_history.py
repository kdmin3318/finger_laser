import pytest

from hybrid.tracking import TrackingSample
from tests.test_gestures import BENT, LEFT, RIGHT
from tests.test_mouse import setup_controller


def observation(timestamp, angle, tip, mode, bent=False):
    finger = 0 if mode == "left" else 1
    angles = [180, 60 if mode == "left" else 180, 60, 60]
    angles[finger] = angle
    measured = tuple((a, 1.3 if a > 150 else 0.9) for a in angles)
    vectors = [(0, -0.2, 0), (0, -0.2, 0)]
    vectors[finger] = (0, -0.2 * angle / 180, 0)
    states = (BENT if mode == "left" else LEFT) if bent else (LEFT if mode == "left" else RIGHT)
    return TrackingSample(timestamp, tip, states, metrics=measured, finger_vectors=tuple(vectors))


@pytest.mark.parametrize("mode", ["left", "right"])
def test_reproduces_changed_preparation_angle_and_clicks_before_slow_curl(mode):
    c, backend, now = setup_controller()
    timeline = []
    for i in range(10):
        timeline.append(observation(i * 0.03, 156, (0.5, 0.5), mode))
    for i in range(6):
        timeline.append(observation(0.3 + i * 0.03, 180, (0.5, 0.5), mode))
    for i, angle in enumerate((175, 170, 165, 160, 155)):
        timeline.append(observation(0.48 + i * 0.03, angle, (0.53 + i * 0.03, 0.53 + i * 0.03), mode))
    for i in range(10):
        timeline.append(observation(0.63 + i * 0.03, 105, (0.75, 0.75), mode, bent=True))
    frozen = []
    for sample in timeline:
        now[0] = sample.timestamp
        c.update(sample)
        if sample.timestamp >= 0.48:
            frozen.append(c.output_position)
    # 기존 코드는 reference=156을 유지해 (620,496)에서 클릭했다.
    assert c.last_click_position == (500, 400)
    assert set(frozen) == {(500, 400)}
    assert c.click_onset.timestamp < 0.48
    backend.click.assert_called_once_with(mode)


@pytest.mark.parametrize("mode", ["left", "right"])
def test_bend_can_leave_roi_without_losing_valid_prebend_anchor(mode):
    c, backend, now = setup_controller()
    c.map_point = lambda tip: (tip[0] * 1000, tip[1] * 800) if tip[1] <= 0.6 else None
    for i in range(10):
        now[0] = i * 0.03
        c.update(observation(now[0], 180, (0.5, 0.5), mode))
    for i in range(10):
        now[0] = 0.3 + i * 0.03
        c.update(observation(now[0], 105, (0.8, 0.8), mode, bent=True))
    assert c.last_click_position == (500, 400)
    backend.click.assert_called_once_with(mode)


def test_hand_translation_with_small_angle_noise_is_not_early_curl():
    c, backend, now = setup_controller()
    for i in range(10):
        now[0] = i * 0.03
        c.update(observation(now[0], 180, (0.5, 0.5), "left"))
    now[0] = 0.3
    sample = observation(0.3, 176, (0.6, 0.5), "left")
    # 손 전체 이동: 손끝과 MCP의 상대 벡터는 그대로다.
    from dataclasses import replace
    c.update(replace(sample, finger_vectors=((0, -0.2, 0), (0, -0.2, 0))))
    assert not c.gesture.frozen
    backend.click.assert_not_called()


def test_bending_progress_can_take_longer_than_a_quarter_second():
    c, backend, now = setup_controller()
    for i in range(10):
        now[0] = i * 0.03
        c.update(observation(now[0], 180, (0.5, 0.5), "left"))
    for i, angle in enumerate(range(175, 100, -3)):
        now[0] = 0.3 + i * 0.03
        c.update(observation(now[0], angle, (0.6, 0.6), "left", bent=angle <= 115))
    for i in range(8):
        now[0] += 0.03
        c.update(observation(now[0], 105, (0.7, 0.7), "left", bent=True))
    assert c.last_click_position == (500, 400)
    backend.click.assert_called_once_with("left")


def test_gradual_subdegree_steps_use_sustained_trend_not_late_folded_position():
    c, backend, now = setup_controller()
    for i in range(10):
        now[0] = i * 0.03
        c.update(observation(now[0], 180, (0.5, 0.5), "left"))
    for i in range(1, 251):
        angle = 180 - i * 0.3
        now[0] = 0.27 + i * 0.03
        tip = (0.5 + (180 - angle) * 0.001, 0.5)
        c.update(observation(now[0], angle, tip, "left", bent=angle <= 115))
    assert c.click_onset.reason == "sustained_closing_trend"
    assert c.last_click_position == (500, 400)
    backend.click.assert_called_once_with("left")


@pytest.mark.parametrize("mode", ["left", "right"])
def test_foreshortened_bend_uses_length_trend_before_angle_changes(mode):
    from dataclasses import replace
    c, backend, now = setup_controller()
    finger = 0 if mode == "left" else 1

    def sample(timestamp, ratio, tip):
        original = observation(timestamp, 175, tip, mode, bent=ratio <= 1.02)
        measured = list(original.metrics)
        measured[finger] = (175, ratio)
        vectors = list(original.finger_vectors)
        vectors[finger] = (0, -0.2 * ratio / 1.35, 0)
        return replace(original, metrics=tuple(measured), finger_vectors=tuple(vectors))

    for i in range(10):
        now[0] = i * 0.03
        c.update(sample(now[0], 1.35, (0.5, 0.5)))
    for i in range(1, 81):
        now[0] = 0.27 + i * 0.03
        ratio = max(0.98, 1.35 - i * 0.005)
        c.update(sample(now[0], ratio, (0.5 + i * 0.003, 0.5)))
    assert c.click_onset.reason == "sustained_closing_trend"
    assert c.last_click_position == (500, 400)
    backend.click.assert_called_once_with(mode)
