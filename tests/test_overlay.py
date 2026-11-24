"""카메라 하드웨어 없이 overlay의 키 입력과 추적 스레드 수명을 검증한다."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from apps import overlay
from pointer.detector import ClassicDetector
from pointer.segment import SkinModel


def run_tracker(monkeypatch, tracker):
    """실제 작업 스레드에서 세 프레임을 처리하고 정상적으로 종료한다."""
    class Camera:
        reads = 0
        released = False

        def read(self):
            self.reads += 1
            if self.reads == 3:
                tracker.stop_event.set()
            frame = np.full((72, 128, 3), (80 + self.reads, 120, 180), np.uint8)
            return True, frame

        def release(self):
            self.released = True

    camera = Camera()
    monkeypatch.setattr(overlay, "open_camera", lambda: camera)
    tracker.start()
    tracker.join(timeout=5)
    if tracker.is_alive():
        tracker.stop_event.set()
        tracker.join(timeout=2)
        pytest.fail("추적 스레드가 멈췄습니다")
    assert camera.released
    return camera


def test_skin_first_save_keeps_frames_flowing(monkeypatch, tmp_path):
    path = tmp_path / "data" / "skin_hist.npy"
    monkeypatch.setattr(overlay, "SKIN_PATH", path)
    detector = ClassicDetector(region=overlay.DEFAULT_REGION)
    detector.detect = Mock(wraps=detector.detect)
    tracker = overlay.Tracker(overlay.POINT_ROI, lambda: detector)
    tracker.commands.append("bg")
    tracker.commands.append("skin")

    camera = run_tracker(monkeypatch, tracker)

    assert tracker.error is None
    assert tracker.command_error is None
    assert detector.detect.call_count == camera.reads == 3
    assert detector.bg._n == 3
    assert tracker.latest()[3] is not None
    assert tracker.latest()[4] > 0
    np.testing.assert_array_equal(SkinModel.load(path).hist, detector.skin.hist)


def test_skin_save_failure_keeps_frames_flowing(monkeypatch, tmp_path):
    monkeypatch.setattr(overlay, "SKIN_PATH", tmp_path / "data" / "skin_hist.npy")
    monkeypatch.setattr(SkinModel, "save", Mock(side_effect=PermissionError("read only")))
    detector = ClassicDetector(region=overlay.DEFAULT_REGION)
    original_skin = detector.skin
    detector.detect = Mock(wraps=detector.detect)
    tracker = overlay.Tracker(overlay.POINT_ROI, lambda: detector)
    tracker.commands.append("skin")

    run_tracker(monkeypatch, tracker)

    assert tracker.error is None
    assert "read only" in tracker.command_error
    assert detector.skin is not original_skin
    assert detector.detect.call_count == 3
    assert tracker.latest()[3] is not None


@pytest.mark.parametrize("phase", ["initialization", "detection"])
def test_worker_error_is_reported_and_camera_released(monkeypatch, phase):
    def make_detector():
        if phase == "initialization":
            raise RuntimeError("initialization failed")
        detector = ClassicDetector()
        detector.detect = Mock(side_effect=RuntimeError("detection failed"))
        return detector

    tracker = overlay.Tracker(overlay.POINT_ROI, make_detector)
    run_tracker(monkeypatch, tracker)
    assert tracker.error == f"RuntimeError: {phase} failed"


@pytest.mark.parametrize("key,command", [(Qt.Key.Key_B, "bg"), (Qt.Key.Key_S, "skin")])
def test_keys_enqueue_without_taking_result_lock(key, command):
    tracker = overlay.Tracker(overlay.POINT_ROI, ClassicDetector)
    control = SimpleNamespace(classic=True, tracker=tracker)
    # 결과 잠금이 잡혀 있어도 Qt 키 처리와 명령 전달은 진행되어야 한다.
    with tracker.lock:
        overlay.ControlWindow.keyPressEvent(control, QKeyEvent(QEvent.Type.KeyPress, key,
                                                              Qt.KeyboardModifier.NoModifier))
    assert tracker.commands == [command]


def test_current_interaction_drops_lost_hand_instead_of_reusing_old_tip(monkeypatch):
    from hybrid.detector import HybridDetection
    detector = ClassicDetector()
    detector.detect = Mock(side_effect=[
        HybridDetection(tip=(0.8, 0.3), fingers=1,
                        finger_states=("extended", "bent", "bent", "bent")),
        HybridDetection(), HybridDetection()])
    tracker = overlay.Tracker(overlay.POINT_ROI, lambda: detector)
    run_tracker(monkeypatch, tracker)
    assert tracker.error is None
    assert tracker.latest()[0] == (0.8, 0.3)  # 기존 레이저의 짧은 유예 동작은 유지한다.
    timestamp, tip, states = tracker.latest_interaction()
    assert timestamp > 0
    assert tip is states is None  # 마우스에는 손실을 즉시 알린다.


def test_optional_worker_diagnostics_and_capture_timestamp(monkeypatch):
    tracker = overlay.Tracker(overlay.POINT_ROI, ClassicDetector, debug=True)
    run_tracker(monkeypatch, tracker)
    assert tracker.error is None
    info = tracker.latest_debug()
    assert info["fps"] > 0
    assert info["classic_ms"] > 0
    assert info["frame_age_ms"] >= info["preview_ms"] >= 0
    assert tracker.latest_tracking_sample().timestamp == tracker.latest_interaction()[0]
