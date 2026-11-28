from unittest.mock import Mock, call

import pytest

from apps import common


@pytest.mark.parametrize(("platform", "backends"), [
    ("darwin", [common.cv2.CAP_AVFOUNDATION]),
    ("win32", [common.cv2.CAP_MSMF, common.cv2.CAP_DSHOW]),
])
def test_open_camera_uses_native_backend(monkeypatch, platform, backends):
    cameras = [Mock() for _ in backends]
    for i, camera in enumerate(cameras):
        camera.isOpened.return_value = i == len(cameras) - 1
        camera.get.side_effect = [640, 480]
    capture = Mock(side_effect=cameras)
    monkeypatch.setattr(common.sys, "platform", platform)
    monkeypatch.setattr(common.cv2, "VideoCapture", capture)

    assert common.open_camera(1, 640, 480) is cameras[-1]
    assert capture.call_args_list == [call(1, backend) for backend in backends]
    for camera in cameras[:-1]:
        camera.release.assert_called_once_with()
    assert cameras[-1].set.call_args_list == [
        call(common.cv2.CAP_PROP_FRAME_WIDTH, 640), call(common.cv2.CAP_PROP_FRAME_HEIGHT, 480)]


def test_mac_camera_failure_explains_permission(monkeypatch):
    camera = Mock()
    camera.isOpened.return_value = False
    monkeypatch.setattr(common.sys, "platform", "darwin")
    monkeypatch.setattr(common.cv2, "VideoCapture", Mock(return_value=camera))

    with pytest.raises(RuntimeError, match="개인정보 보호 및 보안 → 카메라"):
        common.open_camera()
    camera.release.assert_called_once_with()
