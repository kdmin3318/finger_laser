from types import SimpleNamespace

import numpy as np
import pytest

from apps.benchmark_hybrid import benchmark
from hybrid.diagnostics import TrackingDiagnostics, format_debug


def test_diagnostics_uses_elapsed_fps_and_counts_switch_loss_and_return():
    diagnostics = TrackingDiagnostics()
    out = SimpleNamespace(tip=(0.5, 0.5), timings={"classic_total": 0.01, "mediapipe_total": 0.02})
    for i, (source, status) in enumerate((("fused", "tracked"), ("held", "coasting"),
                                          ("none", "lost"), ("mediapipe", "tracked"))):
        out.source, out.tracking_state = source, status
        result = diagnostics.record(1 + i * 0.1, 60, 5, 35, out)
    assert result["fps"] == pytest.approx(10)
    assert result["classic_ms"] == 10
    assert result["mediapipe_ms"] == 20
    assert result["switches"] == 3
    assert result["dropouts"] == result["losses"] == result["recoveries"] == 1
    assert "source=mediapipe" in format_debug(result)


def test_benchmark_separates_processing_capacity_from_camera_fps():
    now = [0.0]
    def detect(frame):
        now[0] += 0.01
        return SimpleNamespace(source="fused", timings={"classic_total": 0.004, "mediapipe_total": 0.006})
    def preview(frame, out):
        now[0] += 0.002
    result = benchmark(SimpleNamespace(detect=detect), np.zeros((72, 128, 3)),
                       frames=3, warmup=1, preview=preview, clock=lambda: now[0])
    assert result["timings"]["preview_ms"]["median"] == pytest.approx(2)
    assert result["processing_fps"] == pytest.approx(1000 / 12)
    assert result["sources"] == {"fused": 3}
    assert result["frames"] == 3


@pytest.mark.parametrize("frames,warmup", [(0, 1), (1, -1)])
def test_benchmark_rejects_empty_runs(frames, warmup):
    with pytest.raises(ValueError):
        benchmark(None, None, frames=frames, warmup=warmup)


def test_diagnostics_separates_model_missing_landmarks_from_rejected_tip_jump():
    from tests.test_mouse import setup_controller
    diagnostics = TrackingDiagnostics()
    out = SimpleNamespace(tip=(0.5, 0.5), timings={}, source="held", tracking_state="coasting")
    for i, reason in enumerate(("missing_landmarks", "isolated_tip_jump", "isolated_tip_jump", None)):
        out.rejection = reason
        result = diagnostics.record(i * 0.03, 5, 3, 180, out)
    assert result["rejections"] == {"missing_landmarks": 1, "isolated_tip_jump": 2}
    mouse, _, now = setup_controller()
    now[0] = 1
    mouse.update((0, (0.5, 0.5), None))
    debug = format_debug(result, mouse)
    assert "state=MOVE" in debug and "input_reject=stale_sample" in debug
