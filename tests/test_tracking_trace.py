import json

import pytest

from apps.replay_tracking import replay
from hybrid.coordinates import map_mouse_point
from hybrid.trace import TrackingTrace, mouse_snapshot
from hybrid.tracking import TrackingSample
from tests.test_gestures import BENT, LEFT, RIGHT, LEFT_CLICK
from tests.test_mouse import setup_controller


@pytest.mark.parametrize("mode", ["left", "right"])
def test_recorded_lock_and_click_replay_same_fixed_coordinate_without_os_input(tmp_path, mode):
    path = tmp_path / "curl.jsonl"
    trace = TrackingTrace(path, dict(screen_dpr=2, mirror_applications=1))
    c, backend, now = setup_controller()
    mapping = dict(roi=(0, 0, 1, 1), geometry=(0, 0, 1001, 801), homography=None)
    c.map_point = lambda tip: map_mouse_point(tip, **mapping).screen
    click_pose = LEFT_CLICK if mode == "left" else LEFT
    other_pose = LEFT if mode == "left" else LEFT_CLICK
    poses = ([LEFT] * 10 + [RIGHT] * 10 + [click_pose] * 15
             + [RIGHT] * 10 + [other_pose] * 15 + [RIGHT] * 10 + [click_pose] * 15 + [BENT] * 10)
    frames = [TrackingSample(i * 0.03, (0.5, 0.5) if i < 10 else (0.8, 0.8), pose)
              for i, pose in enumerate(poses)]
    for sample in frames:
        now[0] = sample.timestamp
        c.update(sample)
        trace.write(dict(event="frame", now=now[0], sample=sample, mapping=mapping,
                         projection=map_mouse_point(sample.tip, **mapping),
                         mouse=mouse_snapshot(c), allowed=True))
    trace.close()
    result = replay(path)
    assert result["os_input"] is False
    opposite = "right" if mode == "left" else "left"
    assert result["clicks"] == [dict(button=button, screen=(500, 400)) for button in (mode, opposite, mode)]
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert data[0]["context"]["screen_dpr"] == 2
    assert data[0]["schema"] == 2 and data[0]["context"]["gesture_policy"] == "two_finger_lock_v6"
    assert data[-1]["mouse"]["anchor"] is None
    assert data[-1]["mouse"]["gesture_state"] == "UNLOCK"
    assert all(row["mouse"]["screen"] == [500, 400] for row in data[1:])


def test_replay_reports_corner_rejection_instead_of_moving_there(tmp_path):
    path = tmp_path / "corner.jsonl"
    trace = TrackingTrace(path, {})
    c, backend, now = setup_controller()
    mapping = dict(roi=(0.66, 0.12, 0.94, 0.47), geometry=(0, 0, 1440, 900), homography=None)
    c.map_point = lambda tip: map_mouse_point(tip, **mapping).screen
    for i in range(25):
        sample = TrackingSample(i * 0.03, (0.8, 0.3) if i < 10 else (0.97, 0.7), LEFT)
        now[0] = sample.timestamp
        c.update(sample)
        trace.write(dict(event="frame", now=now[0], sample=sample, mapping=mapping,
                         mouse=mouse_snapshot(c), allowed=True))
    trace.close()
    result = replay(path)
    assert result["mapping_rejections"] == {"outside_roi": 15}
    assert result["final_screen"] != (1439, 899)
    assert result["max_output_step"] == 0
    assert result["clicks"] == []


def test_invalid_numeric_observation_is_still_serializable(tmp_path):
    path = tmp_path / "invalid.jsonl"
    trace = TrackingTrace(path, {})
    trace.write(dict(event="invalid", tip=(float("nan"), float("inf"))))
    trace.close()
    assert json.loads(path.read_text().splitlines()[1])["tip"] == ["nan", "inf"]


def test_replay_uses_last_session_when_trace_is_appended(tmp_path):
    path = tmp_path / "sessions.jsonl"
    first = TrackingTrace(path, {})
    first.close()
    second = TrackingTrace(path, {})
    last_session = second.session
    second.close()
    result = replay(path)
    assert result["session"] == last_session
    assert result["clicks"] == []


@pytest.mark.parametrize("event", ["display_changed", "mapping_mode_changed"])
def test_replay_does_not_compare_coordinates_from_different_dpi_planes(tmp_path, event):
    from hybrid.tracking import TrackingSample
    from tests.test_gestures import LEFT
    path = tmp_path / "dpi_planes.jsonl"
    trace = TrackingTrace(path, {})
    for i, geometry in enumerate(((0, 0, 1440, 900), (0, 0, 2880, 1800))):
        if i:
            trace.write(dict(event=event))
        trace.write(dict(event="frame", now=i * 0.03,
                         sample=TrackingSample(i * 0.03, (0.5, 0.5), LEFT),
                         mapping=dict(roi=(0, 0, 1, 1), geometry=geometry, homography=None),
                         allowed=True, mouse=dict(enabled=True)))
    trace.close()
    result = replay(path)
    assert result["final_screen"] == (1440, 900)
    assert result["max_output_step"] == 0  # 중앙점은 물리적으로 같고 논리 좌표만 달라졌다.


def test_replay_manual_unlock_discards_prepared_click_and_can_lock_again(tmp_path):
    path = tmp_path / "manual_unlock.jsonl"
    trace = TrackingTrace(path, {})
    mapping = dict(roi=(0, 0, 1, 1), geometry=(0, 0, 1001, 801), homography=None)
    poses = [LEFT] * 10 + [RIGHT] * 10 + [LEFT_CLICK] * 15 + [LEFT] * 10 + [RIGHT] * 10 + [LEFT_CLICK] * 15
    for i, pose in enumerate(poses):
        if i == 20:
            trace.write(dict(event="pointer_lock_released"))
        timestamp = i * 0.04
        trace.write(dict(event="frame", now=timestamp,
                         sample=TrackingSample(timestamp, (0.5, 0.5), pose), mapping=mapping,
                         allowed=True, mouse=dict(enabled=True)))
    trace.close()
    result = replay(path)
    assert result["clicks"] == [dict(button="left", screen=(500, 400))]
    assert result["os_input"] is False
