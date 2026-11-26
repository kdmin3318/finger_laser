"""마우스 좌표 변환. 유효하지 않은 검출을 화면 모서리로 clamp하지 않는다."""
from dataclasses import dataclass
import math

import numpy as np

DEFAULT_MOUSE_ROI = (0.08, 0.08, 0.92, 0.75)  # 아래쪽에는 손바닥이 영상에 남을 여유를 둔다.


@dataclass(frozen=True)
class MappingResult:
    valid: bool
    reason: str
    camera: tuple | None = None
    local: tuple | None = None
    screen: tuple | None = None
    denominator: float | None = None


def normalized_point(point):
    return (point is not None and len(point) == 2
            and all(math.isfinite(v) and 0 <= v <= 1 for v in point))


def valid_roi(roi):
    return (len(roi) == 4 and all(math.isfinite(v) for v in roi)
            and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)


def valid_homography(matrix):
    try:
        h = np.asarray(matrix, float)
        return h.shape == (3, 3) and np.isfinite(h).all() and np.linalg.cond(h) < 1e12
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return False


def map_mouse_point(tip, roi, geometry, homography=None, camera_size=None, calibration_camera_size=None,
                    allow_roi_edges=False):
    """입력은 반전된 전체 카메라의 정규화 좌표, 출력은 Qt 전역 논리 좌표다."""
    if not normalized_point(tip):
        return MappingResult(False, "invalid_camera_coordinate", tip)
    if not valid_roi(roi):
        return MappingResult(False, "invalid_roi", tip)
    gx, gy, width, height = geometry
    if width <= 1 or height <= 1 or not all(math.isfinite(v) for v in geometry):
        return MappingResult(False, "invalid_screen_geometry", tip)
    denominator = None
    reason = "ok"
    if homography is not None:
        if camera_size and calibration_camera_size:
            if (len(camera_size) != 2 or len(calibration_camera_size) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                               for size in (camera_size, calibration_camera_size) for v in size)):
                return MappingResult(False, "invalid_calibration_camera_size", tip)
            if abs(camera_size[0] / camera_size[1] - calibration_camera_size[0] / calibration_camera_size[1]) > 0.01:
                return MappingResult(False, "calibration_camera_aspect_changed", tip)
        if not valid_homography(homography):
            return MappingResult(False, "invalid_homography", tip)
        h = np.asarray(homography, float)
        p = np.array([*tip, 1.0])
        projected = h @ p
        denominator = float(projected[2])
        if abs(denominator) <= 1e-8 * np.linalg.norm(h[2]) * np.linalg.norm(p):
            return MappingResult(False, "homography_horizon", tip, denominator=denominator)
        x, y = map(float, projected[:2] / denominator)
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height):
            return MappingResult(False, "outside_calibrated_screen", tip, (x, y), denominator=denominator)
        # 기하학적 화면 끝과 마지막 픽셀 사이의 1픽셀 차이만 처리한다.
        x, y = min(x, width - 1), min(y, height - 1)
    else:
        x0, y0, x1, y1 = roi
        u, v = (tip[0] - x0) / (x1 - x0), (tip[1] - y0) / (y1 - y0)
        if not (0 <= u <= 1 and 0 <= v <= 1):
            if not allow_roi_edges:
                return MappingResult(False, "outside_roi", tip, (u * (width - 1), v * (height - 1)))
            # 기본 작업 영역을 넘어선 유효한 손끝은 화면 가장자리에 머문다.
            # 잘못된 정규화 좌표와 발산한 보정 행렬은 이 경로에 도달하지 않는다.
            u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
            reason = "roi_edge"
        x, y = u * (width - 1), v * (height - 1)
    return MappingResult(True, reason, tip, (x, y), (gx + x, gy + y), denominator)


def valid_calibration(data, width, height):
    """기존 9점 저장 형식을 검사하고, 저장된 오차가 아닌 실제 재투영 오차를 확인한다."""
    try:
        if data.get("coordinate_space", "mirrored_normalized_camera") != "mirrored_normalized_camera":
            return False
        camera_size = data.get("camera_size")
        if camera_size is not None and (len(camera_size) != 2 or not all(
                isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in camera_size)):
            return False
        h = np.asarray(data["H"], float)
        camera, targets = np.asarray(data["cam"], float), np.asarray(data["targets"], float)
        if not valid_homography(h) or camera.shape != (9, 2) or targets.shape != (9, 2):
            return False
        if not np.isfinite(camera).all() or not np.isfinite(targets).all():
            return False
        if data.get("screen_coordinate_space", "qt_logical_local") != "qt_logical_local":
            return False
        if not ((targets >= 0).all() and (targets <= (width, height)).all()):
            return False
        if not ((camera >= 0).all() and (camera <= 1).all()):
            return False
        if np.any(np.ptp(targets, axis=0) < np.array([width, height]) * 0.4):
            return False
        q = (h @ np.c_[camera, np.ones(9)].T).T
        if not (np.all(q[:, 2] > 1e-8) or np.all(q[:, 2] < -1e-8)):
            return False
        errors = np.linalg.norm(q[:, :2] / q[:, 2:] - targets, axis=1)
        return float(np.mean(errors)) <= 0.08 * math.hypot(width, height)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return False
