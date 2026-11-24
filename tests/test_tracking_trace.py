import json

import pytest

from apps.replay_tracking import replay
from hybrid.coordinates import map_mouse_point
from hybrid.trace import TrackingTrace, mouse_snapshot
from tests.test_bend_history import observation
from tests.test_mouse import setup_controller


@pytest.mark.parametrize("mode", ["left", "right"])
def test_recorded_curl_replays_same_prebend_coordinate_without_os_input(tmp_path, mode):
    path = tmp_path / "curl.jsonl"
    trace = TrackingTrace(path, dict(screen_dpr=2, mirror_applications=1))
    c, backend, now = setup_controller()
    mapping = dict(roi=(0, 0, 1, 1), geometry=(0, 0, 1001, 801), homography=None)
    c.map_point = lambda tip: map_mouse_point(tip, **mapping).screen
    frames = ([observation(i * 0.03, 156, (0.5, 0.5), mode) for i in range(10)]
              + [observation(0.3 + i * 0.03, 180, (0.5, 0.5), mode) for i in range(6)]
              + [observation(0.48 + i * 0.03, angle, (0.53 + i * 0.03, 0.53 + i * 0.03), mode)
                 for i, angle in enumerate((175, 170, 165, 160, 155))]
              + [observation(0.63 + i * 0.03, 105, (0.75, 0.75), mode, bent=True) for i in range(10)])
    for sample in frames:
        now[0] = sample.timestamp
        c.update(sample)
        trace.write(dict(event="frame", now=now[0], sample=sample, mapping=mapping,
                         projection=map_mouse_point(sample.tip, **mapping),
                         mouse=mouse_snapshot(c), allowed=True))
    trace.close()
    result = replay(path)
    assert result["os_input"] is False
    assert result["clicks"] == [dict(button=mode, screen=(500, 400))]
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert data[0]["context"]["screen_dpr"] == 2
    assert data[-1]["mouse"]["onset"]["timestamp"] < 0.48


def test_replay_reports_corner_rejection_instead_of_moving_there(tmp_path):
    path = tmp_path / "corner.jsonl"
    trace = TrackingTrace(path, {})
    c, backend, now = setup_controller()
    mapping = dict(roi=(0.66, 0.12, 0.94, 0.47), geometry=(0, 0, 1440, 900), homography=None)
    c.map_point = lambda tip: map_mouse_point(tip, **mapping).screen
    for i in range(25):
        sample = observation(i * 0.03, 180, (0.8, 0.3) if i < 10 else (0.97, 0.7), "left")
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


def test_replay_does_not_compare_coordinates_from_different_dpi_planes(tmp_path):
    from hybrid.tracking import TrackingSample
    from tests.test_gestures import LEFT
    path = tmp_path / "dpi_planes.jsonl"
    trace = TrackingTrace(path, {})
    for i, geometry in enumerate(((0, 0, 1440, 900), (0, 0, 2880, 1800))):
        if i:
            trace.write(dict(event="display_changed"))
        trace.write(dict(event="frame", now=i * 0.03,
                         sample=TrackingSample(i * 0.03, (0.5, 0.5), LEFT),
                         mapping=dict(roi=(0, 0, 1, 1), geometry=geometry, homography=None),
                         allowed=True, mouse=dict(enabled=True)))
    trace.close()
    result = replay(path)
    assert result["final_screen"] == (1440, 900)
    assert result["max_output_step"] == 0  # 중앙점은 물리적으로 같고 논리 좌표만 달라졌다.
