from unittest.mock import Mock

import cv2
import numpy as np
from apps.common import open_camera


def test_camera_requests_mjpeg_then_size_and_30fps_and_releases_failed_backend(monkeypatch):
    failed, camera = Mock(), Mock()
    failed.isOpened.return_value = False
    camera.isOpened.return_value = True
    camera.read.return_value = (True, np.full((8, 8, 3), 80, np.uint8))
    camera.get.side_effect = lambda prop: {cv2.CAP_PROP_FRAME_WIDTH: 960,
        cv2.CAP_PROP_FRAME_HEIGHT: 540, cv2.CAP_PROP_FPS: 30}[prop]
    monkeypatch.setattr(cv2, "VideoCapture", Mock(side_effect=[failed, camera]))
    assert open_camera(width=960, height=540, fps=30, mjpeg=True) is camera
    failed.release.assert_called_once()
    settings = [call.args for call in camera.set.call_args_list]
    assert settings[0] == (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    assert (cv2.CAP_PROP_FRAME_WIDTH, 960) in settings
    assert (cv2.CAP_PROP_FRAME_HEIGHT, 540) in settings
    assert (cv2.CAP_PROP_FPS, 30) in settings


def test_opened_camera_with_undecodable_mjpeg_retries_default_640_mode(monkeypatch):
    bad, good = Mock(), Mock()
    bad.isOpened.return_value = good.isOpened.return_value = True
    bad.read.return_value = (False, None)
    good.read.return_value = (True, np.full((8, 8, 3), 80, np.uint8))
    good.get.side_effect = lambda prop: {cv2.CAP_PROP_FRAME_WIDTH: 640,
        cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FPS: 30}[prop]
    monkeypatch.setattr(cv2, "VideoCapture", Mock(side_effect=[bad, good]))
    assert open_camera(width=960, height=540, fps=30, mjpeg=True) is good
    bad.release.assert_called_once()
    assert bad.read.call_count == 3
    settings = [call.args for call in good.set.call_args_list]
    assert (cv2.CAP_PROP_FRAME_WIDTH, 640) in settings
    assert (cv2.CAP_PROP_FRAME_HEIGHT, 480) in settings
    assert not any(prop == cv2.CAP_PROP_FOURCC for prop, value in settings)


def test_legacy_camera_defaults_do_not_force_new_codec_or_fps(monkeypatch):
    camera = Mock()
    camera.get.return_value = 720
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=camera))
    open_camera()
    assert [call.args for call in camera.set.call_args_list] == [
        (cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720)]
