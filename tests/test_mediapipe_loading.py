from unittest.mock import Mock

from baseline import mediapipe_detector


def test_model_is_loaded_as_bytes_for_unicode_paths(monkeypatch, tmp_path):
    model = tmp_path / "한글 경로" / "hand_landmarker.task"
    model.parent.mkdir()
    model.write_bytes(b"model bytes")
    monkeypatch.setattr(mediapipe_detector, "MODEL_PATH", model)
    create = Mock()
    monkeypatch.setattr(mediapipe_detector.vision.HandLandmarker, "create_from_options", create)

    assert mediapipe_detector.create_landmarker() is create.return_value
    options = create.call_args.args[0]
    assert options.base_options.model_asset_buffer == b"model bytes"
    assert options.base_options.model_asset_path is None
    assert options.running_mode == mediapipe_detector.vision.RunningMode.VIDEO
