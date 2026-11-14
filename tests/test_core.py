"""직접 구현한 알고리즘을 OpenCV 결과(정답지)와 비교한다. OpenCV 는 여기 테스트에서만 쓴다."""
import ast
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from pointer import calib, color, filters, morph, segment, shape
from pointer.detector import ClassicDetector
from tests.synth import hand_mask, render

ROOT = Path(__file__).resolve().parent.parent


def test_core_does_not_import_opencv():
    """규칙: 핵심 로직(pointer/)은 OpenCV 등 영상처리 라이브러리를 쓰지 않는다."""
    banned = {"cv2", "mediapipe", "skimage", "scipy", "PIL"}
    for py in (ROOT / "pointer").glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                assert n.split(".")[0] not in banned, f"{py.name} imports {n}"


def test_ycrcb_matches_opencv():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    y, cr, cb = color.bgr_to_ycrcb(img)
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    for ours, k in ((y, 0), (cr, 1), (cb, 2)):
        assert np.abs(ours.astype(int) - ref[..., k]).max() <= 1


def test_downscale_matches_area_resize():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
    ours = color.downscale(img, 4)
    ref = cv2.resize(img, (32, 18), interpolation=cv2.INTER_AREA)
    assert np.abs(ours.astype(int) - ref).max() <= 1


@pytest.mark.parametrize("r", [1, 2, 3])
def test_morphology_matches_opencv(r):
    rng = np.random.default_rng(3)
    m = rng.random((50, 70)) > 0.6
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    u8 = m.astype(np.uint8)
    assert np.array_equal(morph.dilate(m, r), cv2.dilate(u8, k).astype(bool))
    assert np.array_equal(morph.erode(m, r), cv2.erode(u8, k).astype(bool))
    assert np.array_equal(morph.opening(m, r), cv2.morphologyEx(u8, cv2.MORPH_OPEN, k).astype(bool))
    assert np.array_equal(morph.closing(m, r), cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k).astype(bool))


def test_components_match_opencv():
    rng = np.random.default_rng(4)
    m = morph.opening(rng.random((90, 120)) > 0.55, 1)
    comps = morph.label_components(m)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    assert comps["count"] == n - 1
    assert sorted(comps["areas"].astype(int).tolist()) == sorted(stats[1:, cv2.CC_STAT_AREA].tolist())
    big = int(np.argmax(comps["areas"]))
    ours = morph.component_mask(comps, big, m.shape)
    ref_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    assert np.array_equal(ours, labels == ref_label)


@pytest.mark.parametrize("fingers", [(-90,), (-130, -90, -50), (-160, -125, -90, -55, -20)])
def test_contour_and_hull_match_opencv(fingers):
    m, _ = hand_mask(fingers=fingers)
    contour = shape.trace_contour(m)
    ref = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    ref = max(ref, key=len)[:, 0, :]
    # 같은 경계 픽셀 집합이어야 한다
    assert set(map(tuple, contour.tolist())) == set(map(tuple, ref.tolist()))
    # 윤곽으로 둘러싼 넓이도 같아야 한다(신발끈 공식)
    area = lambda p: 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
    assert area(contour.astype(float)) == pytest.approx(cv2.contourArea(ref), rel=1e-6)
    hull = contour[shape.convex_hull(contour)]
    ref_hull = cv2.convexHull(contour)[:, 0, :]
    assert set(map(tuple, hull.tolist())) == set(map(tuple, ref_hull.tolist()))


def test_homography_matches_opencv_and_recovers_points():
    h_true = np.array([[1.8, 0.1, 30], [-0.05, 1.6, 12], [1e-4, 2e-4, 1]])
    src = np.array([[x, y] for y in (50, 200, 350) for x in (80, 320, 560)], float)  # 9점
    dst = calib.apply_homography(h_true, src)
    rng = np.random.default_rng(5)
    noisy = dst + rng.normal(0, 1.0, dst.shape)
    h = calib.find_homography(src, noisy)
    h_cv, _ = cv2.findHomography(src, noisy, 0)  # 0 = 모든 점 최소제곱
    probe = np.array([[200, 120], [500, 300]], float)
    assert np.abs(calib.apply_homography(h, probe) - calib.apply_homography(h_cv, probe)).max() < 1.0
    assert calib.reprojection_error(h, src, noisy).mean() < 2.0


def test_hold_collector_waits_for_stillness():
    rng = np.random.default_rng(9)
    c = calib.HoldCollector(hold=0.9, max_spread=0.006)  # 판정 로직 자체를 엄격한 값으로 검사
    t, out = 0.0, None
    for i in range(30):  # 1초 동안 크게 움직임 -> 확정되면 안 된다
        t += 1 / 30
        assert c.add((0.3 + 0.01 * i, 0.5), t) is None
    for _ in range(40):  # 멈춰서 미세하게 떨림 -> 약 0.9초 뒤 확정
        t += 1 / 30
        out = c.add((0.6 + rng.normal(0, 0.002), 0.4 + rng.normal(0, 0.002)), t)
        if out:
            break
    assert out is not None and abs(out[0] - 0.6) < 0.003 and abs(out[1] - 0.4) < 0.003
    assert c.add(None, t + 0.1) is None and c.progress == 0.0  # 손을 놓치면 처음부터


def test_nine_point_calibration_maps_fingertip_to_screen():
    """카메라 손끝 좌표(정규화)와 화면 표적 9쌍으로 H 를 구하면 사이 지점도 맞게 옮겨야 한다."""
    targets = calib.grid_targets(1440, 900)
    h_true = np.array([[3000.0, 150, -1900], [-80, 2400, -350], [0.05, 0.1, 1]])  # 카메라 -> 화면(원근 포함)
    h_inv = np.linalg.inv(h_true)
    cam = calib.apply_homography(h_inv, np.array(targets))           # 각 표적을 가리킬 때의 손끝
    rng = np.random.default_rng(10)
    cam_noisy = cam + rng.normal(0, 0.001, cam.shape)                # 손끝 측정 잡음
    h = calib.find_homography(cam_noisy, targets)
    assert calib.reprojection_error(h, cam_noisy, targets).mean() < 6
    probe_screen = np.array([[400.0, 300], [1000, 650]])
    probe_cam = calib.apply_homography(h_inv, probe_screen)
    assert np.abs(calib.apply_homography(h, probe_cam) - probe_screen).max() < 8


def test_otsu_matches_opencv():
    rng = np.random.default_rng(6)
    vals = np.r_[rng.normal(0.25, 0.05, 3000), rng.normal(0.7, 0.07, 2000)].clip(0, 1)
    ours = segment.otsu_threshold(vals)
    t_cv, _ = cv2.threshold((vals * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(ours * 255 - t_cv) <= 3


def test_one_euro_reduces_jitter_and_follows_motion():
    rng = np.random.default_rng(7)
    f = filters.OneEuroFilter(min_cutoff=1.0, beta=0.01)
    still = [f(500 + rng.normal(0, 3), i / 30) for i in range(90)]
    assert np.std(still[30:]) < 1.0   # 정지 시 떨림 3px -> 1px 미만
    f.reset()
    moving = [f(i * 20.0, i / 30) for i in range(60)]  # 600 px/s 등속 이동
    assert 60 * 20 - moving[-1] < 30  # 지연이 작다(30px 미만 뒤처짐)


@pytest.mark.parametrize("fingers,expected", [
    ((), 0),                              # 주먹
    ((-90,), 1),                          # 검지만
    ((-110, -70), 2),
    ((-150, -115, -80, -45), 4),
])
def test_finger_count_on_synthetic_hand(fingers, expected):
    m, _ = hand_mask(fingers=fingers)
    cx, cy, r = shape.palm_center(m)
    n, _ = shape.count_fingers(m, cx, cy, 1.7 * r)
    assert n == expected


@pytest.mark.parametrize("angle", [-90, -70, -110])
def test_detector_finds_index_tip(angle):
    m, tips = hand_mask(h=180, w=320, fingers=(angle,))
    small = render(m)
    frame = cv2.resize(small, (1280, 720), interpolation=cv2.INTER_NEAREST)  # 실제 카메라 크기
    det = ClassicDetector(scale=4)
    det.sample_skin(frame, (0.45, 0.6, 0.55, 0.7))   # 손바닥 위의 상자
    out = det.detect(frame)
    assert out.fingers == 1 and out.active
    tx, ty = out.tip[0] * 320, out.tip[1] * 180
    # 두꺼운 선의 끝은 둥글게 반폭(7px)만큼 더 나와 있으므로 실제 손끝은 그만큼 바깥
    a = math.radians(angle)
    gx, gy = tips[0][0] + 7 * math.cos(a), tips[0][1] + 7 * math.sin(a)
    assert math.hypot(tx - gx, ty - gy) < 3  # 처리 해상도 기준 3px 이내


def test_detector_ignores_empty_scene():
    frame = render(np.zeros((180, 320), bool))
    det = ClassicDetector(scale=2)
    assert det.detect(frame).tip is None


def test_background_subtraction_removes_static_skin_colored_object():
    """피부색과 같은 정지 물체(예: 나무 책상)를 배경 차분이 지워야 한다."""
    m_obj = np.zeros((180, 320), bool)
    m_obj[10:60, 10:120] = True                  # 피부색 '책상'
    m_hand, tips = hand_mask(fingers=(-90,))
    empty, scene = render(m_obj, seed=1), render(m_obj | m_hand, seed=2)
    det = ClassicDetector(scale=1, min_area=0.002)
    det.sample_skin(scene, (0.45, 0.6, 0.55, 0.7))
    while not det.add_background(empty):
        pass
    out = det.detect(scene)
    assert out.active
    assert not out.hand_mask[10:60, 10:120].any()


def test_palm_center_not_pulled_toward_arm_by_holes():
    """손바닥에 잡음 구멍이 있어도 중심은 팔이 아니라 손바닥에 있어야 한다."""
    m, _ = hand_mask(fingers=(-90,))
    rng = np.random.default_rng(8)
    holes = rng.random(m.shape) < 0.01
    # 파이프라인과 같은 순서: 닫힘(r=2)으로 구멍을 메운 뒤 손바닥 중심을 구한다
    cx, cy, r = shape.palm_center(morph.closing(m & ~holes, 2))
    assert abs(cx - 160) < 4 and abs(cy - 115) < 6
    assert 24 < r < 34  # 타원 손바닥(반축 30, 36)의 내접원 반경 ~30
