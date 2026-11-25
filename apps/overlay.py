"""투명 오버레이로 슬라이드(PPT) 위에 레이저 포인터 점 띄우기.

- 화면 전체를 덮는 투명 창을 항상 맨 위에 띄우고, 마우스 클릭은 아래 창(PPT)으로 통과시킨다.
- 손끝 검출기: classic(기본), mediapipe(비교용), hybrid(고전 영상처리 + MediaPipe).
- 검지 하나만 폈을 때만 점을 켜고(--no-gate 로 끔), 1€ 필터로 떨림을 줄인다.
- --mouse는 기존 미리보기 손끝과 포인터를 맞춘다. F4 손끝 일치, F2 바탕화면, F3 고정 해제, C 보정.
- 카메라 좌표 -> 화면 좌표: 9점 캘리브레이션(c)을 했으면 그 호모그래피, 안 했으면
  카메라 안의 노란 사각형(ROI)을 화면 전체로 늘리는 선형 대응.

조작(컨트롤 창이 선택된 상태에서):
  q/ESC 종료, Space 레이저 켜기/끄기, p 미리보기, g 검지 조건 켜기/끄기
  c 9점 캘리브레이션 시작(진행 중 ESC 로 취소), x 캘리브레이션 지우기
  (classic) b 배경 저장(손 빼고), s 피부색 샘플(하늘색 상자에 손바닥)
  (--mouse) m 마우스 일시정지/재개, 검지 굽힘 좌클릭, 검지를 편 채 중지 굽힘 우클릭
실행 예: python -m apps.overlay                       (classic, 주 모니터)
        python -m apps.overlay --detector mediapipe
        python -m apps.overlay --detector hybrid --mouse
        python -m apps.overlay --screen 1             (두 번째 모니터, 예: 프로젝터 확장 화면)
"""
import argparse
import json
import math
import random
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QVBoxLayout, QWidget

from apps.common import (DATA, DEFAULT_REGION, POINT_ROI, SAMPLE_BOX, SKIN_PATH, draw_detection, norm_rect_px,
                         open_camera, proc_to_frame)
from pointer.calib import HoldCollector, apply_homography, find_homography, grid_targets, reprojection_error
from pointer.detector import ClassicDetector
from pointer.filters import OneEuro2D
from pointer.segment import SkinModel
from hybrid.tracking import TrackingSample
from hybrid.coordinates import DEFAULT_MOUSE_ROI

LOST_TIMEOUT = 0.15  # 손을 이 시간(s) 이상 못 찾으면 점을 서서히 끈다
SMOOTH_TIME = 0.06   # 스프링 평활 시간(s). 작을수록 빠르게 따라오고, 클수록 부드럽다
GLOW_RADIUS = 34     # 레이저 빛 번짐 반경(px)
PREVIEW_WIDTH = 960  # 미리보기 원본 폭. 창 크기에 맞춰 Qt 에서 축소/확대한다
# 1€ 필터(화면 px 단위). min_cutoff 를 낮추면 정지 시 떨림이 줄고, beta 를 높이면 빠른 움직임 지연이 준다
EURO_MIN_CUTOFF = 1.0
CALIB_PATH = DATA / "calibration.json"
CALIB_RADIUS = 0.07     # 레이저가 표적에서 화면 짧은 변의 7% 안에 있어야 합격(1440x900 이면 63px)
CALIB_COOLDOWN = 0.6    # 표적 하나를 끝낸 뒤 손을 옮길 시간(s). 이 동안은 수집하지 않는다
CALIB_MIN_SEP = 0.025   # 새 점이 이미 기록한 점과 이보다 가까우면(정규화) 같은 자리로 보고 버린다
CALIB_MAX_ERR = 0.08  # 평균 재투영 오차가 화면 대각선의 8% 를 넘으면 실패로 보고 저장하지 않는다
# 미리보기에 캘리브레이션 영역을 그릴 때 바깥 8점을 도는 순서(3x3 격자, 행 우선 번호)
RING = [0, 1, 2, 5, 8, 7, 6, 3]
EURO_BETA = 0.007


def smooth_damp(cur, target, vel, smooth_time, dt):
    """임계 감쇠 스프링으로 cur 를 target 쪽으로 이동(속도가 연속이라 계단이 안 보인다)."""
    omega = 2.0 / smooth_time
    x = omega * dt
    decay = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
    change = cur - target
    temp = (vel + change * omega) * dt
    vel = (vel - temp * omega) * decay
    return target + (change + temp) * decay, vel


class Tracker(threading.Thread):
    """카메라 + 손 추적을 별도 스레드에서 돌리고 최신 결과만 보관한다."""

    def __init__(self, roi, make_detector, debug=False, camera_options=None, preview_details=True):
        super().__init__(daemon=True)
        self.roi = roi
        self.make_detector = make_detector
        self.detector = None
        self.commands = []       # UI 스레드 -> 추적 스레드 요청("bg", "skin")
        self.command_error = None
        self.bg_capturing = False
        self.active = False
        self.fingers = 0
        self.calib_cam_pts = None   # 캘리브레이션 때 모은 손끝 카메라 좌표(미리보기 표시용)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.tip = None          # (x, y) 정규화 좌표, 좌우 반전된 화면 기준
        self.tip_time = 0.0
        self.preview = None      # 미리보기용 RGB 프레임
        self.fps = 0.0
        self.want_preview = True
        self.error = None
        self.interaction = (0.0, None, None)  # 현재 프레임 시각/검지/굽힘 상태(이전 좌표 재사용 금지)
        self.tracking_sample = None
        self.debug = debug
        self.debug_info = None
        self.camera_options = camera_options
        self.camera_info = None
        self.camera_ready = False
        self.preview_details = preview_details
        self.want_background = False
        self.hand_cutout = None
        self.want_hand = False

    def run(self):
        cap = None
        try:
            cap = open_camera(**self.camera_options) if self.camera_options is not None else open_camera()
            if self.camera_options is not None:
                self.camera_info = dict(requested=self.camera_options,
                    width=cap.get(cv2.CAP_PROP_FRAME_WIDTH), height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                    reported_fps=cap.get(cv2.CAP_PROP_FPS))
            self.detector = self.make_detector()
            prev = time.perf_counter()
            frame_times = deque(maxlen=60)
            diagnostics = None
            if self.debug:
                from hybrid.diagnostics import TrackingDiagnostics
                diagnostics = TrackingDiagnostics()
            classic = isinstance(self.detector, ClassicDetector)
            while not self.stop_event.is_set():
                loop_start = time.perf_counter()
                ok, frame = cap.read()
                captured_at = time.perf_counter()
                if not ok:
                    self.error = "프레임을 읽지 못했습니다."
                    break
                frame = np.ascontiguousarray(frame[:, ::-1])  # 거울 모드
                camera_ready = bool(frame.size and np.max(frame) > 8)
                if classic:
                    self._handle_commands(frame)
                out = self.detector.detect(frame)

                now = time.perf_counter()
                preview = (self._draw_preview(frame, out, classic and self.preview_details)
                           if self.want_preview or self.want_background else None)
                hand = None
                if self.want_hand and getattr(out, "landmarks", None) is not None:
                    from hybrid.hand_cutout import make_hand_cutout
                    hand = make_hand_cutout(frame, out.landmarks, captured_at, getattr(self.detector, "skin", None))
                published_at = time.perf_counter()
                frame_times.append(published_at)
                fps = ((len(frame_times) - 1) / max(published_at - frame_times[0], 1e-6)
                       if len(frame_times) > 1 else 1 / max(published_at - prev, 1e-6))
                debug_info = (diagnostics.record(published_at, (captured_at - loop_start) * 1000,
                              (published_at - now) * 1000, (published_at - captured_at) * 1000, out)
                              if diagnostics is not None else None)
                with self.lock:
                    if out.tip is not None:
                        self.tip, self.tip_time = out.tip, now
                    self.active, self.fingers = out.active, out.fingers
                    self.fps = fps
                    self.preview = preview
                    self.hand_cutout = hand
                    self.camera_ready = camera_ready
                    self.interaction = (captured_at, out.tip, getattr(out, "finger_states", None))
                    self.tracking_sample = TrackingSample(*self.interaction,
                        source=getattr(out, "source", "classic"),
                        status=getattr(out, "tracking_state", "tracked"),
                        metrics=getattr(out, "finger_metrics", None),
                        finger_vectors=getattr(out, "finger_vectors", None),
                        raw_classic=getattr(out, "raw_classic", None),
                        raw_mediapipe=getattr(out, "raw_mediapipe", None),
                        fused_tip=getattr(out, "fused_tip", out.tip),
                        frame_size=(frame.shape[1], frame.shape[0]),
                        rejection=getattr(out, "rejection", None),
                        timings=tuple(out.timings.items()))
                    self.debug_info = debug_info
        except Exception as e:  # 초기화뿐 아니라 실행 중 오류도 컨트롤 창에 표시한다
            self.error = f"{type(e).__name__}: {e}"
        finally:
            if hasattr(self.detector, "close"):
                self.detector.close()
            if cap is not None:
                cap.release()

    def _handle_commands(self, frame):
        det = self.detector
        while self.commands:
            cmd = self.commands.pop(0)
            if cmd == "bg":
                det.bg.reset()
                self.bg_capturing = True
            elif cmd == "skin":
                det.sample_skin(frame, SAMPLE_BOX)
                try:
                    # debug_view는 시작할 때 data를 만든다. overlay도 첫 저장을 보장한다.
                    SKIN_PATH.parent.mkdir(parents=True, exist_ok=True)
                    det.skin.save(SKIN_PATH)
                except OSError as e:
                    # 디스크 저장 실패가 카메라 스레드를 종료시키면 안 된다.
                    self.command_error = f"피부색은 적용했지만 저장하지 못했습니다: {e}"
                else:
                    self.command_error = None
        if self.bg_capturing and det.add_background(frame):
            self.bg_capturing = False

    def _draw_preview(self, frame, out, classic):
        h, w = frame.shape[:2]
        preview_width = min(PREVIEW_WIDTH, w)
        k = preview_width / w
        img = (frame.copy() if preview_width == w else cv2.resize(frame, (preview_width, round(h * k))))
        ph, pw = img.shape[:2]
        cam_pts = self.calib_cam_pts
        if cam_pts is not None and len(cam_pts) == 9:
            ring = np.array([[cam_pts[i][0] * pw, cam_pts[i][1] * ph] for i in RING], np.int32)
            cv2.polylines(img, [ring], True, (0, 255, 0), 3)        # 초록: 캘리브레이션된 화면 영역
        else:
            p0, p1 = norm_rect_px(self.roi, pw, ph)
            cv2.rectangle(img, p0, p1, (0, 220, 255), 3)             # 노란 ROI(화면 대응 영역)
        for x, y in (cam_pts or []):
            cv2.circle(img, (int(x * pw), int(y * ph)), 6, (0, 255, 0), -1)
        if isinstance(self.detector, ClassicDetector):
            r0, r1 = norm_rect_px(self.detector.region, pw, ph)
            cv2.rectangle(img, r0, r1, (200, 200, 200), 1)          # 손 탐색 영역
            s0, s1 = norm_rect_px(SAMPLE_BOX, pw, ph)
            cv2.rectangle(img, s0, s1, (255, 255, 0), 2)            # 하늘색 피부 샘플 상자
        if classic:
            draw_detection(img, out, proc_to_frame(self.detector, frame.shape), scale_to_img=k)
            if getattr(out, "landmarks", None) is not None and out.tip is not None:
                cv2.circle(img, (int(out.tip[0] * pw), int(out.tip[1] * ph)), 8, (255, 0, 255), 2)
        elif out.tip is not None:
            color = (0, 0, 255) if out.active else (120, 120, 255)
            cv2.circle(img, (int(out.tip[0] * pw), int(out.tip[1] * ph)), 10, color, -1)
        landmarks = getattr(out, "landmarks", None)
        if landmarks is not None:
            states = getattr(out, "finger_states", None)
            for finger, (base, end, name, color) in enumerate(((5, 8, "INDEX", (0, 0, 255)),
                                                              (9, 12, "MIDDLE", (0, 255, 0)))):
                for a in range(base, end):
                    p0 = (int(landmarks[a][0] * pw), int(landmarks[a][1] * ph))
                    p1 = (int(landmarks[a + 1][0] * pw), int(landmarks[a + 1][1] * ph))
                    cv2.line(img, p0, p1, color, 2)
                tip = landmarks[end][:2]
                point = (int(tip[0] * pw), int(tip[1] * ph))
                cv2.circle(img, point, 7, color, -1)
                label = name + ": " + (states[finger] if states else "unknown")
                cv2.putText(img, label, (12, 28 + finger * 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def latest(self):
        with self.lock:
            return self.tip, self.tip_time, self.active, self.preview, self.fps

    def latest_interaction(self):
        with self.lock:
            return self.interaction

    def latest_tracking_sample(self):
        with self.lock:
            return self._tracking_sample_unlocked()

    def _tracking_sample_unlocked(self):
        if self.tracking_sample is not None and self.tracking_sample.timestamp == self.interaction[0]:
            return self.tracking_sample
        return TrackingSample(*self.interaction)

    def latest_bundle(self):
        with self.lock:
            return (self.tip, self.tip_time, self.active, self.preview, self.fps,
                    self._tracking_sample_unlocked())

    def latest_render_bundle(self):
        with self.lock:
            return (self.tip, self.tip_time, self.active, self.preview, self.fps,
                    self._tracking_sample_unlocked(), self.hand_cutout)

    def latest_debug(self):
        with self.lock:
            return self.debug_info


def map_to_screen(tip, roi, width, height, homography=None):
    """카메라 정규화 좌표 -> 화면 픽셀.

    캘리브레이션 호모그래피가 있으면 그것을, 없으면 ROI 사각형을 화면 전체로 늘리는 선형 대응을 쓴다.
    """
    if homography is not None:
        x, y = apply_homography(homography, tip)
        return QPointF(min(max(x, 0.0), width), min(max(y, 0.0), height))
    x0, y0, x1, y1 = roi
    u = min(max((tip[0] - x0) / (x1 - x0), 0.0), 1.0)
    v = min(max((tip[1] - y0) / (y1 - y0), 0.0), 1.0)
    return QPointF(u * width, v * height)


def load_calibration(width, height):
    """저장된 캘리브레이션. 화면 크기가 다르면(다른 모니터) 쓰지 않는다."""
    if not CALIB_PATH.exists():
        return None, None
    try:
        d = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(d, dict):
        return None, None
    if (d.get("width"), d.get("height")) != (width, height):
        print(f"저장된 캘리브레이션은 {d.get('width')}x{d.get('height')} 화면용이라 쓰지 않습니다.")
        return None, None
    from hybrid.coordinates import valid_calibration
    if not valid_calibration(d, width, height):
        print("저장된 캘리브레이션의 좌표/행렬/재투영 오차가 유효하지 않습니다. c로 다시 보정하세요.")
        return None, None
    d["mean_err_px"] = float(reprojection_error(np.array(d["H"], float), d["cam"], d["targets"]).mean())
    return np.array(d["H"], float), d


class LaserOverlay(QWidget):
    """클릭이 통과되는 투명 전체화면 창에 레이저 점을 그린다."""

    def __init__(self, screen):
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool  # 작업 표시줄에 안 보이게
                         | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        if hasattr(screen, "geometryChanged"):
            self.setScreen(screen)
            screen.geometryChanged.connect(lambda *_: self.setGeometry(screen.geometry()))
            screen.logicalDotsPerInchChanged.connect(lambda *_: self.setGeometry(screen.geometry()))
        self.setGeometry(screen.geometry())
        self.pos = None                  # 화면에 그려지는 (평활된) 위치
        self.vel = QPointF(0, 0)         # 스프링 평활용 속도(px/s)
        self.trail = deque(maxlen=10)    # 꼬리 잔상
        self.alpha = 0.0                 # 나타나기/사라지기 페이드
        self.enabled = True
        self.last_t = time.perf_counter()
        self.dirty = None                # 직전에 그린 영역(지울 때 필요)
        self.calib_view = None           # 캘리브레이션 중이면 표적/진행 상태(dict)
        self.hand_cutout = self.hand_image = None

    def set_hand(self, hand):
        if hand is self.hand_cutout:
            return
        previous = self._hand_bounds()
        self.hand_cutout = hand
        self.hand_image = None
        if hand is not None:
            rgba = hand.rgba
            self.hand_image = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
                                     QImage.Format.Format_RGBA8888)
        if previous is not None:
            self.update(previous)

    def _hand_rect(self):
        if self.hand_cutout is None or self.pos is None:
            return None
        from hybrid.hand_cutout import hand_rect
        return QRectF(*hand_rect(self.hand_cutout, (self.pos.x(), self.pos.y()), (self.width(), self.height())))

    def _hand_bounds(self):
        rect = self._hand_rect()
        return rect.toAlignedRect().adjusted(-2, -2, 2, 2) if rect is not None else None

    def step(self, target, visible, immediate=False):
        """렌더 타이머마다 호출. target 쪽으로 부드럽게 이동하고 페이드를 갱신한다."""
        now = time.perf_counter()
        dt = min(now - self.last_t, 0.05)
        self.last_t = now
        if target is not None:
            if immediate or self.pos is None or self.alpha < 0.05:
                self.pos = QPointF(target)  # 다시 나타날 때는 바로 그 자리에서 시작
                self.vel = QPointF(0, 0)
                self.trail.clear()
            else:
                # 카메라 좌표는 30fps 계단식으로 들어오므로, 속도가 끊기지 않는
                # 임계 감쇠 스프링으로 따라가 60Hz 화면에서 미끄럽게 보이게 한다.
                # (떨림 제거는 그 앞단의 1€ 필터가 맡는다)
                self.pos, self.vel = smooth_damp(self.pos, target, self.vel, SMOOTH_TIME, dt)
        goal = 1.0 if (visible and self.enabled) else 0.0
        self.alpha += (goal - self.alpha) * (1 - math.exp(-dt / 0.06))
        if self.pos is not None and self.alpha > 0.01:
            self.trail.append(QPointF(self.pos))
        else:
            self.trail.clear()

        if self.calib_view is not None:
            self.update()  # 캘리브레이션 화면은 전체를 다시 그린다
            self.dirty = None
            return
        # 전체화면 대신 레이저 주변만 다시 그린다(이전 위치도 지워야 하므로 합집합).
        rect = self._bounds()
        region = rect if self.dirty is None else (rect.united(self.dirty) if rect else self.dirty)
        if region is not None:
            self.update(region)
        self.dirty = rect

    def _bounds(self):
        if self.pos is None or not self.trail:
            return None
        xs = [p.x() for p in self.trail] + [self.pos.x()]
        ys = [p.y() for p in self.trail] + [self.pos.y()]
        m = GLOW_RADIUS * 1.1 + 4
        rect = QRect(int(min(xs) - m), int(min(ys) - m),
                     int(max(xs) - min(xs) + 2 * m), int(max(ys) - min(ys) + 2 * m))
        hand = self._hand_bounds()
        return rect.united(hand) if hand is not None else rect

    def paintEvent(self, _):
        if self.calib_view is not None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_calibration(p, self.calib_view)
            p.end()
            return
        if self.pos is None or self.alpha <= 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.hand_image is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self._hand_rect(), self.hand_image)
        p.setPen(Qt.PenStyle.NoPen)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)  # 빛이 겹치면 더 밝게

        # 꼬리: 지나온 자리에 옅고 작은 빛을 남긴다
        n = len(self.trail)
        for i, pt in enumerate(list(self.trail)[:-1]):
            k = (i + 1) / n
            self._glow(p, pt, radius=10 * k + 4, strength=0.35 * k * k * self.alpha, core=False)

        # 본체: 미세하게 깜빡이는 빛 번짐 + 하얗게 타는 중심
        flicker = 1.0 + random.uniform(-0.06, 0.06)
        self._glow(p, self.pos, radius=GLOW_RADIUS * flicker, strength=0.55 * self.alpha, core=False)
        self._glow(p, self.pos, radius=11 * flicker, strength=1.0 * self.alpha, core=True)
        p.end()

    def _paint_calibration(self, p, cv):
        """반투명하게 화면을 어둡게 하고, 현재 표적과 진행 링, 안내 문구를 그린다."""
        p.fillRect(self.rect(), QColor(0, 0, 0, 90))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(80, 220, 120))
        for x, y in cv["done"]:
            p.drawEllipse(QPointF(x, y), 7, 7)
        i, targets = cv["index"], cv["targets"]
        if i < len(targets):
            c = QPointF(*targets[i])
            r = cv["radius"]
            inside = cv["inside"]
            p.setPen(QPen(QColor(80, 220, 120, 230) if inside else QColor(255, 255, 255, 150), 2,
                          Qt.PenStyle.SolidLine if inside else Qt.PenStyle.DashLine))
            p.setBrush(QColor(80, 220, 120, 45) if inside else Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r, r)                  # 허용 범위: 레이저가 이 안에 있어야 링이 찬다
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 220), 2))
            p.drawEllipse(c, 28, 28)
            p.drawLine(c + QPointF(-42, 0), c + QPointF(-14, 0))
            p.drawLine(c + QPointF(14, 0), c + QPointF(42, 0))
            p.drawLine(c + QPointF(0, -42), c + QPointF(0, -14))
            p.drawLine(c + QPointF(0, 14), c + QPointF(0, 42))
            if cv["progress"] > 0:
                p.setPen(QPen(QColor(80, 220, 120), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawArc(QRectF(c.x() - 36, c.y() - 36, 72, 72), 90 * 16, -int(360 * 16 * cv["progress"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 40, 40))
            p.drawEllipse(c, 8, 8)
        cur = cv.get("cursor")
        if cur is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 160), 7))
            p.drawEllipse(cur, 18, 18)
            p.setPen(QPen(QColor(255, 60, 60), 4))
            p.drawEllipse(cur, 18, 18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 60, 60))
            p.drawEllipse(cur, 3, 3)
        lines = [f"캘리브레이션 {min(i + 1, len(targets))} / {len(targets)}",
                 "레이저(빨간 원)를 표적의 큰 원 안에 넣고 1초 멈추세요 (ESC 취소)", cv["hint"]]
        font = QFont()
        font.setPointSize(18)
        font.setBold(True)
        p.setFont(font)
        y = self.height() * 0.28 - 60  # 위쪽 표적 줄(10%)과 가운데 줄(50%) 사이: 표적과 안 겹친다
        for text in lines:
            if not text:
                continue
            rect = QRectF(0, y, self.width(), 40)
            p.setPen(QColor(0, 0, 0, 200))
            p.drawText(rect.translated(2, 2), Qt.AlignmentFlag.AlignHCenter, text)
            p.setPen(QColor(255, 255, 255))
            p.drawText(rect, Qt.AlignmentFlag.AlignHCenter, text)
            y += 40

    @staticmethod
    def _glow(p, center, radius, strength, core):
        g = QRadialGradient(center, radius)
        a = int(255 * min(strength, 1.0))
        if core:
            g.setColorAt(0.0, QColor(255, 255, 255, a))
            g.setColorAt(0.35, QColor(255, 120, 120, a))
            g.setColorAt(0.7, QColor(255, 20, 20, int(a * 0.8)))
            g.setColorAt(1.0, QColor(255, 0, 0, 0))
        else:
            g.setColorAt(0.0, QColor(255, 30, 30, a))
            g.setColorAt(0.4, QColor(255, 0, 0, int(a * 0.35)))
            g.setColorAt(1.0, QColor(255, 0, 0, 0))
        p.setBrush(g)
        p.drawEllipse(center, radius, radius)


class ControlWindow(QWidget):
    """카메라 미리보기와 상태 표시. 이 창을 닫으면 전체가 종료된다."""

    def __init__(self, tracker, overlay, roi, gate=True, classic=True, mouse_backend=None, trace_writer=None,
                 use_saved_calibration=None, dpi_info=None, allow_roi_edges=False, camera_background=None,
                 preview_alignment=None):
        super().__init__()
        self.tracker, self.overlay, self.roi = tracker, overlay, roi
        self.allow_roi_edges = allow_roi_edges
        self.camera_background = camera_background
        self.preview_alignment = (camera_background is not None if preview_alignment is None else preview_alignment)
        tracker.want_hand = mouse_backend is not None and not self.preview_alignment
        self._calibration_restore_alignment = False
        self.desktop_exit_hotkey = None
        self.preview_hotkey = None
        self._background_ready = False
        self._camera_wait_started = time.perf_counter()
        self.gate, self.classic = gate, classic
        self.euro = OneEuro2D(min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA)
        self.last_sample_t, self.target = None, None
        geo = overlay.geometry()
        if self.preview_alignment:
            use_saved_calibration = False
        if use_saved_calibration is None:
            use_saved_calibration = mouse_backend is None
        self.use_saved_calibration = use_saved_calibration
        self.homography, info = load_calibration(geo.width(), geo.height()) if use_saved_calibration else (None, None)
        self.calib_err = info["mean_err_px"] if info else None
        if tracker.debug:
            print("Calibration " + json.dumps(dict(active=self.homography is not None,
                  ignored=not use_saved_calibration, logical_size=(geo.width(), geo.height()),
                  stored_screen_units=info.get("screen_coordinate_space", "legacy_qt_logical") if info else None,
                  stored_dpr=info.get("screen_dpr") if info else None,
                  roi=roi, allow_roi_edges=allow_roi_edges,
                  mapping="calibrated" if self.homography is not None else "roi")), flush=True)
        self.calibration_info = info
        self.mapping_camera_size = None
        self.last_mapping = None
        self.trace = trace_writer
        self.dpi_info = dpi_info
        self.display_signature = self._display_signature()
        tracker.calib_cam_pts = info["cam"] if info else None
        self.cal = None                    # 캘리브레이션 진행 상태
        self.notice, self.notice_until = "", 0.0
        self.mouse = None
        self.last_debug_print = 0.0
        if mouse_backend is not None:
            from hybrid.mouse import MouseController
            self.mouse = MouseController(mouse_backend, self._mouse_point, direct=camera_background is not None)
        self.setWindowTitle("레이저 포인터 컨트롤 (q 종료, Space 켜기/끄기, p 미리보기, g 검지 조건, "
                            "c 캘리브레이션, x 캘리브레이션 지우기"
                            + (", b 배경, s 피부색" if classic else "")
                            + (", m 마우스" if mouse_backend is not None else "")
                            + (", F4 손끝 일치, F2 바탕화면 전환" if camera_background is not None else "")
                            + (", F3 고정 해제" if mouse_backend is not None else "") + ")")
        # 기존 미리보기/상태 창을 유지하고 같은 미리보기 안에 포인터를 그린다.
        self.video = camera_background if camera_background is not None else QLabel("카메라 준비 중...")
        if camera_background is not None:
            camera_background.setParent(self, Qt.WindowType.Widget)
            camera_background.key_handler = self.keyPressEvent
            tracker.want_preview = True
        self._shown_preview = self._shown_preview_size = None
        # 창 크기를 바꾸면 미리보기도 비율을 유지하며 따라 커진다(최대화 가능)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setMinimumSize(320, 180)
        if camera_background is None:
            self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addWidget(self.video, 1)
        lay.addWidget(self.status)
        self.resize(720, 470)

        self.timer = QTimer(self)
        # 기본(Coarse) 타이머는 간격이 최대 ~39ms 까지 튀어 끊겨 보였다. Precise 는 ~17ms 이내.
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)  # 약 60Hz로 레이저를 다시 그린다
        if mouse_backend is not None and camera_background is not None and QGuiApplication.platformName() == "windows":
            from hybrid.windows_hotkeys import DesktopExitHotkey, PreviewHotkey
            self.desktop_exit_hotkey = DesktopExitHotkey(self.winId())
            self.preview_hotkey = PreviewHotkey(self.winId())
            if not self.preview_hotkey.set_enabled(True):
                self._notify("F4 전역키 등록 실패: 컨트롤 창을 선택한 상태에서 F4를 사용하세요.")
            self._sync_desktop_exit_hotkey()

    def _sync_desktop_exit_hotkey(self):
        if self.desktop_exit_hotkey is not None:
            if not self.desktop_exit_hotkey.set_enabled(not self.preview_alignment):
                self._notify("F2 전역키 등록/해제 실패: 컨트롤 창을 선택하고 F4로 바탕화면 모드를 해제하세요.")

    def nativeEvent(self, event_type, message):
        for hotkey in (getattr(self, "preview_hotkey", None), getattr(self, "desktop_exit_hotkey", None)):
            if hotkey is not None and hotkey.matches(message):
                self._set_preview_alignment(True)
                return True, 0
        return super().nativeEvent(event_type, message)

    def tick(self):
        self._sync_display_context()
        if self.tracker.error:
            self.overlay.set_hand(None)
            if self.mouse is not None:
                self.mouse.reset()
            self.status.setText(f"에러: {self.tracker.error}")
            if self.camera_background is not None:
                self._show_camera_problem(f"카메라 오류: {self.tracker.error}\nq: 종료")
            return
        tip, tip_time, active, preview, fps, sample, hand = self.tracker.latest_render_bundle()
        self.mapping_camera_size = sample.frame_size
        if self.camera_background is not None:
            if preview is None or not self.tracker.camera_ready:
                elapsed = time.perf_counter() - self._camera_wait_started
                message = ("카메라 영상이 검게 들어옵니다. 카메라 가림/조명/다른 앱의 사용 여부를 확인하세요."
                           if preview is not None else
                           "카메라 영상을 기다리고 있습니다. 다른 앱의 카메라 사용 여부를 확인하세요."
                           if elapsed >= 10 else "카메라 영상을 준비 중입니다… 첫 영상이 확인되면 기존 미리보기에 표시합니다.")
                self._show_camera_problem(message + "\nq: 종료")
                return
            self.camera_background.set_frame(preview, sample.frame_size)
            if not self._background_ready:
                self._background_ready = True
                self.camera_background.setVisible(self.tracker.want_preview)
                if self.preview_alignment:
                    self.overlay.hide()
        found = tip is not None and time.perf_counter() - tip_time < LOST_TIMEOUT
        visible = found and (active or not self.gate)
        if self.cal is not None:
            self._calibration_step(tip if visible else None, tip_time, found)
            visible = False
        shared_mouse = self.mouse is not None and self.mouse.enabled and self.cal is None
        if visible and not shared_mouse:
            if tip_time != self.last_sample_t:  # 새 카메라 샘플이 왔을 때만 필터 갱신
                self.last_sample_t = tip_time
                geo = self.overlay.geometry()
                raw = map_to_screen(tip, self.roi, geo.width(), geo.height(), self.homography)
                x, y = self.euro(raw.x(), raw.y(), tip_time)
                self.target = QPointF(x, y)
        elif not shared_mouse:
            self.euro.reset()
            self.target = None
        if self.mouse is not None:
            self.mouse.update(sample,
                              allowed=self.overlay.enabled and self.cal is None
                              and (not self.preview_alignment or self.tracker.want_preview))
        shared_mouse = self.mouse is not None and self.mouse.enabled and self.cal is None
        if shared_mouse:
            position = self.mouse.output_position
            visible = position is not None and self.mouse.tracking_state not in ("lost", "idle")
            geo = self.overlay.geometry()
            self.target = QPointF(position[0] - geo.x(), position[1] - geo.y()) if visible else None
        show_hand = (shared_mouse and not self.preview_alignment and visible and self.overlay.enabled
                     and self.cal is None and hand is not None and hand.timestamp == sample.timestamp
                     and sample.status in ("tracked", "pose_only")
                     and self.mouse.sample_age_ms is not None and 0 <= self.mouse.sample_age_ms <= 250)
        self.overlay.set_hand(hand if show_hand else None)
        self.overlay.step(self.target, visible, immediate=shared_mouse)
        if self.camera_background is not None:
            pos = self.overlay.pos
            geo = self.overlay.geometry()
            self.camera_background.set_pointer(
                (pos.x() + geo.x(), pos.y() + geo.y()) if pos is not None else None,
                visible and self.overlay.enabled and self.preview_alignment)
        if self.trace is not None:
            from hybrid.coordinates import map_mouse_point
            from hybrid.trace import mouse_snapshot
            mapping = self._mapping_context()
            projection = map_mouse_point(sample.pointer_tip, **mapping) if sample.pointer_tip is not None else None
            observed = None
            if self.mouse is not None and callable(getattr(self.mouse.backend, "cursor_state", None)):
                try:
                    result = self.mouse.backend.cursor_state()
                    observed = result if isinstance(result, dict) else None
                except OSError:
                    pass
            self.trace.write(dict(event="frame", now=self.mouse.clock() if self.mouse is not None else time.perf_counter(),
                                  sample=sample, mapping=mapping, projection=projection,
                                  allowed=self.overlay.enabled and self.cal is None
                                  and (not self.preview_alignment or self.tracker.want_preview),
                                  mouse=mouse_snapshot(self.mouse), observed_cursor=observed,
                                  display_signature=self.display_signature,
                                  expected_physical_cursor=self._expected_physical_cursor()))

        if (self.camera_background is None and preview is not None
                and self.tracker.want_preview and not self.isMinimized()):
            size = self.video.size()
            if preview is not self._shown_preview or size != self._shown_preview_size:
                h, w = preview.shape[:2]
                qimg = QImage(preview.data, w, h, 3 * w, QImage.Format.Format_RGB888)
                pix = QPixmap.fromImage(qimg).scaled(
                    size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self.video.setPixmap(pix)
                self._shown_preview, self._shown_preview_size = preview, size
        state = "켜짐" if self.overlay.enabled else "꺼짐"
        hand = ("검지 인식" if visible else "손 인식(검지만 세우면 켜짐)") if found else "손 없음"
        extra = ""
        if self.classic:
            det = self.tracker.detector
            bg = ("배경 저장 중..." if self.tracker.bg_capturing
                  else "배경 있음" if det is not None and det.bg.ready else "배경 없음(b)")
            extra = f" · {bg} · 손가락 {self.tracker.fingers}"
            if self.tracker.command_error:
                extra += f"\n{self.tracker.command_error}"
        if self.mouse is not None:
            extra += " · 마우스 " + ("켜짐" if self.mouse.enabled else "일시정지") + " (m 전환)"
            extra += f" · {self.mouse.gesture.phase} · 고정 좌표 {self.mouse.click_anchor}"
            extra += f" · 클릭 L/R {self.mouse.click_counts['left']}/{self.mouse.click_counts['right']}"
            poses = self.mouse.finger_states
            extra += (f"\n검지 {poses[0]} · 중지 {poses[1]}" if poses else "\n손가락 자세 확인 중")
            extra += f" · {self.mouse.instruction}"
            if self.mouse.error:
                extra += f"\n마우스 오류: {self.mouse.error}"
            if self.mouse.click_error:
                extra += f"\n클릭 오류(이동 유지): {self.mouse.click_error}"
            if self.mouse.tracking_state == "mapping_rejected" and self.last_mapping is not None:
                extra += f"\n좌표 보류: {self.last_mapping.reason} (ROI/캘리브레이션을 확인하세요)"
        if self.trace is not None and self.trace.error:
            extra += f"\n추적 기록 오류: {self.trace.error}"
        debug_info = self.tracker.latest_debug()
        if debug_info is not None:
            from hybrid.diagnostics import format_debug
            debug_text = format_debug(debug_info, self.mouse)
            extra += f"\n{debug_text}"
            if time.perf_counter() - self.last_debug_print >= 1.0:
                print(debug_text, flush=True)
                self.last_debug_print = time.perf_counter()
        gate = "검지 조건 켜짐" if self.gate else "검지 조건 꺼짐"
        if self.preview_alignment:
            mapping = "손끝 일치(F4): 미리보기 검지 끝에 커서·레이저 표시 · C: 9점 보정 · F2: 바탕화면"
        elif self.homography is not None:
            mapping = f"캘리브레이션 사용 중(평균 오차 {self.calib_err:.0f}px, 초록 영역 = 화면 전체)"
        else:
            mapping = "캘리브레이션 없음(c): 노란 사각형 안에서 움직이면 화면 전체에 대응"
        if self.mouse is not None and not self.preview_alignment:
            mapping += " · 바탕화면 · F2: 바탕화면 해제 · F4: 손끝 일치 · F3: 고정 해제"
        notice = f"\n{self.notice}" if time.perf_counter() < self.notice_until else ""
        camera_info = self.tracker.camera_info
        camera_text = (f" · 장치 보고 {camera_info['reported_fps']:g}fps" if camera_info else "")
        self.status.setText(f"추적 {fps:.1f} fps{camera_text} · {hand} · 레이저 {state} · {gate}{extra}\n"
                            f"{mapping}{notice}")
        if self.camera_background is not None:
            hud_state = self.mouse.gesture.phase if self.mouse.enabled and self.overlay.enabled else "PAUSED"
            self.camera_background.set_hud(
                f"추적 {fps:.1f} fps{camera_text} · {hud_state} · "
                f"L/R {self.mouse.click_counts['left']}/{self.mouse.click_counts['right']} · q: 종료 · p: 미리보기 · m: 마우스 전환\n"
                + self.mouse.instruction)

    def _show_camera_problem(self, message):
        self._background_ready = False
        if self.mouse is not None:
            self.mouse.reset()
        self.camera_background.hide()
        self.overlay.set_hand(None)
        self.camera_background.set_pointer(None, False)
        self.overlay.hide()
        self.status.setText(message)
        self.show()

    def _mouse_point(self, tip):
        from hybrid.coordinates import map_mouse_point
        result = map_mouse_point(tip, **ControlWindow._mapping_context(self))
        self.last_mapping = result
        return result.screen if result.valid else None

    def _mapping_context(self):
        geo = self.overlay.geometry()
        background = getattr(self, "camera_background", None)
        if background is not None and getattr(self, "preview_alignment", True):
            return dict(roi=(0, 0, 1, 1), geometry=background.video_geometry(), homography=None)
        info = getattr(self, "calibration_info", None) or {}
        return dict(roi=self.roi, geometry=(geo.x(), geo.y(), geo.width(), geo.height()),
                    homography=self.homography, camera_size=getattr(self, "mapping_camera_size", None),
                    calibration_camera_size=info.get("camera_size"),
                    allow_roi_edges=getattr(self, "allow_roi_edges", False))

    def _display_signature(self):
        geo = self.overlay.geometry()
        return (geo.x(), geo.y(), geo.width(), geo.height(), self.overlay.devicePixelRatioF())

    def _sync_display_context(self):
        signature = self._display_signature()
        if signature == self.display_signature:
            return
        previous = self.display_signature
        self.display_signature = signature
        if self.cal is not None:
            self.cancel_calibration("화면 배율/배치가 바뀌어 진행 중인 캘리브레이션을 취소했습니다.")
        invalidated = previous[2:4] != signature[2:4] and self.homography is not None
        if invalidated:
            self.homography = self.calib_err = self.calibration_info = None
            self.tracker.calib_cam_pts = None
            self._notify("화면 논리 크기 변경: 기존 보정 파일은 보존하고 이번 실행의 보정을 해제했습니다(c로 다시 보정).")
        if self.mouse is not None:
            self.mouse.reset()
            self.mouse.last_click_position = None
        self.euro.reset()
        self.last_sample_t = self.target = None
        self.overlay.pos = None
        self.overlay.vel = QPointF(0, 0)
        self.overlay.trail.clear()
        self.overlay.alpha = 0.0
        self.overlay.update()
        if self.dpi_info is not None:
            from hybrid.dpi import dpi_snapshot
            self.dpi_info = dpi_snapshot(QGuiApplication.instance())
        if self.trace is not None:
            self.trace.write(dict(event="display_changed", before=previous, after=signature,
                                  calibration_invalidated=invalidated, dpi=self.dpi_info))

    def _expected_physical_cursor(self):
        if self.dpi_info is None or self.mouse is None or self.mouse.output_position is None:
            return None
        if self.dpi_info["windows"].get("native_geometry_units") != "physical":
            return None
        from hybrid.dpi import logical_to_native
        name = self.overlay.screen().name()
        screen = next((s for s in self.dpi_info["screens"] if s["name"] == name), None)
        if screen is None or screen["native_geometry"] is None:
            return None
        try:
            return logical_to_native(self.mouse.output_position, self.display_signature[:4],
                                     screen["native_geometry"], self.display_signature[4])
        except ValueError:
            return None

    # ---- 9점 캘리브레이션 ----
    def _set_preview_alignment(self, enabled):
        if self.camera_background is None or self.preview_alignment == enabled:
            if enabled and self.camera_background is not None:
                self.tracker.want_preview = True
                self.video.show()
                self.showNormal()
                self.raise_()
                self.activateWindow()
            return
        self.preview_alignment = enabled
        self._sync_desktop_exit_hotkey()
        self.tracker.want_hand = not enabled
        if not enabled and tuple(self.roi) == (0, 0, 1, 1):
            self.roi = DEFAULT_MOUSE_ROI
            self.allow_roi_edges = True
            self.tracker.roi = self.roi
        if self.mouse is not None:
            self.mouse.reset()
            self.mouse.motion.direct = True
        self.euro.reset()
        self.last_sample_t = self.target = None
        self.overlay.pos = None
        self.overlay.trail.clear()
        self.overlay.alpha = 0.0
        self.overlay.set_hand(None)
        self.camera_background.set_pointer(None, False)
        self.overlay.setVisible(not enabled)
        if enabled:
            self.tracker.want_preview = True
            self.video.show()
            if self.isMinimized():
                self.showNormal()
            self.raise_()
            self.activateWindow()
        if self.trace is not None:
            self.trace.write(dict(event="mapping_mode_changed", preview_alignment=enabled))

    def start_calibration(self):
        self._calibration_restore_alignment = self.preview_alignment
        self._set_preview_alignment(False)
        geo = self.overlay.geometry()
        self.cal = dict(targets=grid_targets(geo.width(), geo.height()), cam=[], done=[], inside=False,
                        radius=CALIB_RADIUS * min(geo.width(), geo.height()),
                        collector=HoldCollector(), last_t=None, cursor=None, cooldown_until=0.0,
                        moved_hint=False)
        self.tracker.calib_cam_pts = []
        self._sync_calib_view(hint="")

    def cancel_calibration(self, message="캘리브레이션 취소"):
        self.cal = None
        self.overlay.calib_view = None
        self.overlay.update()
        self._restore_preview_points()
        self._set_preview_alignment(self._calibration_restore_alignment)
        self._notify(message)

    def _restore_preview_points(self):
        """미리보기의 초록 영역을 지금 쓰는(저장된) 캘리브레이션 기준으로 되돌린다."""
        info = load_calibration(self.overlay.width(), self.overlay.height())[1] if self.use_saved_calibration else None
        self.tracker.calib_cam_pts = info["cam"] if (info and self.homography is not None) else None

    def _calibration_step(self, tip, tip_time, found):
        cal = self.cal
        if tip is None:
            cal["collector"].reset()
            cal["cursor"], cal["inside"] = None, False
            self.euro.reset()
        elif tip_time != cal["last_t"]:   # 새 카메라 샘플일 때만
            cal["last_t"] = tip_time
            # 지금 가리키는 대략적인 위치(보정 전 대응). 이 원을 표적 위로 옮겨 멈추면 된다
            geo = self.overlay.geometry()
            raw = map_to_screen(tip, self.roi, geo.width(), geo.height(), self.homography)
            cal["cursor"] = QPointF(*self.euro(raw.x(), raw.y(), tip_time))
            tx, ty = cal["targets"][len(cal["cam"])]
            cal["inside"] = math.hypot(cal["cursor"].x() - tx, cal["cursor"].y() - ty) <= cal["radius"]
            if tip_time < cal["cooldown_until"] or not cal["inside"]:
                cal["collector"].reset()   # 레이저가 표적 범위 밖이면 처음부터 다시 센다
                got = None
            else:
                got = cal["collector"].add(tip, tip_time)
            if got is not None and any(math.hypot(got[0] - c[0], got[1] - c[1]) < CALIB_MIN_SEP
                                       for c in cal["cam"]):
                got, cal["moved_hint"] = None, True   # 이전 표적과 같은 자리: 손을 안 옮긴 것
            if got is not None:
                cal["moved_hint"] = False
                cal["cooldown_until"] = tip_time + CALIB_COOLDOWN
                i = len(cal["cam"])
                cal["cam"].append(got)
                cal["done"].append(cal["targets"][i])
                self.tracker.calib_cam_pts = list(cal["cam"])
                if len(cal["cam"]) == len(cal["targets"]):
                    self._finish_calibration()
                    return
        if tip is None:
            hint = "검지 하나만 세워 주세요" if found else "손이 보이지 않습니다 (회색 박스 안에서)"
        elif cal["moved_hint"]:
            hint = "이전 표적과 같은 자리예요. 다음 표적 쪽으로 손을 옮겨 주세요"
        elif not cal["inside"]:
            hint = "레이저(빨간 원)를 표적의 큰 원 안으로 옮기세요"
        else:
            hint = "좋아요, 그대로 멈추세요"
        self._sync_calib_view(hint)

    def _sync_calib_view(self, hint):
        cal = self.cal
        self.overlay.calib_view = dict(targets=cal["targets"], index=len(cal["cam"]), done=cal["done"],
                                       progress=cal["collector"].progress, hint=hint,
                                       cursor=cal.get("cursor"), radius=cal["radius"], inside=cal["inside"])

    def _finish_calibration(self):
        cal, geo = self.cal, self.overlay.geometry()
        h = find_homography(cal["cam"], cal["targets"])
        err = float(reprojection_error(h, cal["cam"], cal["targets"]).mean())
        diag = math.hypot(geo.width(), geo.height())
        self.cal = None
        self.overlay.calib_view = None
        self.overlay.update()
        record = dict(H=h.tolist(), width=geo.width(), height=geo.height(), mean_err_px=err,
                      cam=[list(c) for c in cal["cam"]], targets=[list(t) for t in cal["targets"]],
                      created=time.strftime("%Y-%m-%d %H:%M:%S"))
        record.update(coordinate_space="mirrored_normalized_camera", camera_size=self.mapping_camera_size,
                      screen_coordinate_space="qt_logical_local", roi=self.roi, screen_dpr=self.overlay.devicePixelRatioF())
        DATA.mkdir(exist_ok=True)
        if not np.isfinite(err) or err > CALIB_MAX_ERR * diag:
            (DATA / "calibration_failed.json").write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
            self._restore_preview_points()
            self._set_preview_alignment(self._calibration_restore_alignment)
            self._notify(f"캘리브레이션 실패: 평균 오차 {err:.0f}px 가 너무 큽니다. 다시 해 주세요(c).")
            return
        self.homography, self.calib_err = h, err
        self.use_saved_calibration = True
        self.calibration_info = record
        CALIB_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        self.tracker.calib_cam_pts = list(cal["cam"])
        self._notify(f"캘리브레이션 완료: 평균 오차 {err:.0f}px (저장됨)")

    def clear_calibration(self):
        self.homography, self.calib_err = None, None
        self.calibration_info = None
        self.tracker.calib_cam_pts = None
        if CALIB_PATH.exists():
            CALIB_PATH.unlink()
        self._notify("캘리브레이션 지움: 노란 사각형 방식으로 돌아갑니다")

    def _notify(self, text, seconds=5):
        self.notice, self.notice_until = text, time.perf_counter() + seconds
        print(text, flush=True)

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape and self.cal is not None:
            self.cancel_calibration()
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        elif k == Qt.Key.Key_C and self.cal is None:
            self.start_calibration()
        elif k in (Qt.Key.Key_F4, Qt.Key.Key_F2) and self.cal is None and self.camera_background is not None:
            if not e.isAutoRepeat():
                self._set_preview_alignment(True if k == Qt.Key.Key_F4 else not self.preview_alignment)
        elif k == Qt.Key.Key_F3 and self.cal is None and self.mouse is not None:
            if not e.isAutoRepeat():
                self.mouse.release_lock()
                if self.trace is not None:
                    self.trace.write(dict(event="pointer_lock_released"))
                self._notify("고정 해제: 검지만 펴서 이동하세요.")
        elif k == Qt.Key.Key_X and self.cal is None:
            self.clear_calibration()
        elif k == Qt.Key.Key_Space:
            self.overlay.enabled = not self.overlay.enabled
        elif k == Qt.Key.Key_P:
            self.tracker.want_preview = not self.tracker.want_preview
            if self.camera_background is not None:
                self.video.setVisible(self.tracker.want_preview)
            if not self.tracker.want_preview:
                self._shown_preview = None
                if self.camera_background is None:
                    self.video.setText("미리보기 꺼짐 (p 로 다시 켜기)")
        elif k == Qt.Key.Key_G:
            self.gate = not self.gate
        elif k == Qt.Key.Key_M and self.mouse is not None:
            if not e.isAutoRepeat():
                self.mouse.set_enabled(not self.mouse.enabled)
                self._notify("마우스 제어 " + ("재개" if self.mouse.enabled else "일시정지"))
        elif self.classic and k == Qt.Key.Key_B:
            self.tracker.commands.append("bg")
        elif self.classic and k == Qt.Key.Key_S:
            self.tracker.commands.append("skin")

    def closeEvent(self, e):
        if self.preview_hotkey is not None:
            self.preview_hotkey.set_enabled(False)
        if self.desktop_exit_hotkey is not None:
            self.desktop_exit_hotkey.set_enabled(False)
        self.timer.stop()
        if self.trace is not None:
            self.trace.close()
        if self.mouse is not None:
            self.mouse.reset()
        self.tracker.stop_event.set()
        self.overlay.close()
        if self.camera_background is not None:
            self.camera_background.close_handler = None
            self.camera_background.close()
        QApplication.quit()
        e.accept()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="손끝 레이저 포인터 오버레이")
    ap.add_argument("--screen", type=int, default=None, help="오버레이를 띄울 모니터 번호 (기본: 주 모니터)")
    ap.add_argument("--roi", type=float, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="화면 대응 영역(0~1, --no-camera-background에서 지정, 영역 밖 좌표는 거절)")
    ap.add_argument("--detector", choices=("classic", "mediapipe", "hybrid"), default="classic",
                    help="classic: 직접 구현(기본), mediapipe: 비교용, hybrid: 두 검출기 결합")
    ap.add_argument("--region", type=float, nargs=4, default=DEFAULT_REGION, metavar=("X0", "Y0", "X1", "Y1"),
                    help="classic 검출기가 손을 찾는 카메라 영역(얼굴을 빼면 오검출이 준다)")
    ap.add_argument("--no-gate", action="store_true", help="검지 하나 조건 없이 손끝이 보이면 항상 표시")
    ap.add_argument("--mouse", action="store_true", help="hybrid 모드에서 커서 이동과 좌/우클릭 사용 (Windows)")
    ap.add_argument("--camera-background", action=argparse.BooleanOptionalAction, default=None,
                    help="기존 미리보기의 검지 끝에 커서를 맞춤 (마우스 기본: 켜짐, F4 손끝/F2 바탕화면)")
    ap.add_argument("--camera-width", type=int, help="요청 카메라 폭 (마우스 기본 960, classic 기본 1280)")
    ap.add_argument("--camera-height", type=int, help="요청 카메라 높이 (마우스 기본 540, classic 기본 720)")
    ap.add_argument("--camera-fps", type=float, help="요청 촬영 FPS (마우스 기본 30, 실제 지원 여부는 장치 설정 확인)")
    ap.add_argument("--camera-mjpeg", action=argparse.BooleanOptionalAction, default=None,
                    help="MJPG 요청 여부. 검은 영상/호환성 문제에는 --no-camera-mjpeg 사용")
    ap.add_argument("--opencv-threads", type=int, help="OpenCV 작업 스레드 수 (마우스 기본 1)")
    ap.add_argument("--debug-tracking", action="store_true", help="FPS/처리 시간/검출기/클릭 상태 표시 및 1초 간격 출력")
    ap.add_argument("--trace-tracking", type=Path, metavar="JSONL", help="관절/원시 좌표/ROI/변환/클릭 이력을 JSONL로 기록")
    calibration = ap.add_mutually_exclusive_group()
    calibration.add_argument("--ignore-calibration", action="store_true", help="저장 파일을 보존하고 이번 실행에서는 기존 보정을 사용하지 않음")
    calibration.add_argument("--use-calibration", action="store_true", help="저장 보정을 불러옴 (마우스 모드는 기본적으로 저장 보정을 사용하지 않음)")
    args = ap.parse_args(argv)
    if args.camera_background is None:
        args.camera_background = args.mouse and args.roi is None and not args.use_calibration
    if args.camera_background and not args.mouse:
        ap.error("--camera-background는 --detector hybrid --mouse와 함께 사용하세요.")
    if args.camera_background and (args.use_calibration or args.roi is not None and tuple(args.roi) != (0, 0, 1, 1)):
        ap.error("카메라 창 손끝 일치 모드에서는 ROI/보정을 변경할 수 없습니다. --no-camera-background로 전환하세요.")
    args.camera_configured = args.mouse or any(v is not None for v in
        (args.camera_width, args.camera_height, args.camera_fps, args.camera_mjpeg))
    args.camera_mjpeg = args.mouse if args.camera_mjpeg is None else args.camera_mjpeg
    args.camera_width = args.camera_width if args.camera_width is not None else (960 if args.mouse else 1280)
    args.camera_height = args.camera_height if args.camera_height is not None else (540 if args.mouse else 720)
    args.camera_fps = args.camera_fps if args.camera_fps is not None else (30.0 if args.mouse else None)
    args.opencv_threads = args.opencv_threads if args.opencv_threads is not None else (1 if args.mouse else None)
    if (args.camera_width <= 0 or args.camera_height <= 0
            or args.camera_fps is not None and (not math.isfinite(args.camera_fps) or args.camera_fps <= 0)
            or args.opencv_threads is not None and args.opencv_threads <= 0):
        ap.error("카메라 크기/FPS와 스레드 수는 양수여야 합니다.")
    args.allow_roi_edges = args.mouse and args.roi is None and not args.camera_background
    if args.roi is None:
        args.roi = (0, 0, 1, 1) if args.camera_background else DEFAULT_MOUSE_ROI if args.mouse else POINT_ROI
    args.ignore_calibration = args.ignore_calibration or (args.mouse and not args.use_calibration)
    from hybrid.coordinates import valid_roi
    if not valid_roi(args.roi) or not valid_roi(args.region):
        ap.error("--roi와 --region은 0~1 범위에서 X0 < X1, Y0 < Y1이어야 합니다.")
    if args.mouse and args.detector != "hybrid":
        ap.error("--mouse는 --detector hybrid와 함께 사용하세요.")
    if args.mouse and sys.platform != "win32":
        ap.error("--mouse는 Windows에서 지원합니다.")
    return args


def main():
    args = parse_args()
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    camera_options = (dict(width=args.camera_width, height=args.camera_height,
                           fps=args.camera_fps, mjpeg=args.camera_mjpeg) if args.camera_configured else None)

    if args.detector in ("classic", "hybrid"):
        def make_detector():
            detector_type = ClassicDetector
            if args.detector == "hybrid":
                from hybrid.detector import HybridDetector
                detector_type = HybridDetector
            det = detector_type(region=tuple(args.region))
            if SKIN_PATH.exists():
                det.skin = SkinModel.load(SKIN_PATH)
            return det
    else:
        def make_detector():
            from baseline.mediapipe_detector import MediaPipeDetector
            return MediaPipeDetector()

    from hybrid.dpi import configure_qt_dpi, dpi_snapshot
    configure_qt_dpi()
    app = QApplication(sys.argv)
    dpi_info = dpi_snapshot(app)
    screens = QGuiApplication.screens()
    for i, s in enumerate(screens):
        g = s.geometry()
        print(f"모니터 {i}: {s.name()} 논리 {g.width()}x{g.height()} @({g.x()},{g.y()}) DPR={s.devicePixelRatio():g}", flush=True)
    screen = screens[args.screen] if args.screen is not None else QGuiApplication.primaryScreen()
    if args.debug_tracking or args.trace_tracking is not None:
        print("DPI " + json.dumps(dpi_info, ensure_ascii=False), flush=True)

    trace = None
    if args.trace_tracking is not None:
        from hybrid.trace import TrackingTrace
        try:
            trace = TrackingTrace(args.trace_tracking, dict(
                roi=args.roi, allow_roi_edges=args.allow_roi_edges,
                classic_region=args.region, detector=args.detector, mirror_applications=1,
                ignore_calibration=args.ignore_calibration,
                camera_background=args.camera_background, camera_options=camera_options,
                opencv_threads=args.opencv_threads,
                dpi=dpi_info,
                camera_units="normalized full mirrored frame", screen_units="Qt logical global pixels",
                screen_geometry=[screen.geometry().x(), screen.geometry().y(), screen.geometry().width(), screen.geometry().height()],
                screen_dpr=screen.devicePixelRatio(),
                screens=[dict(name=s.name(), geometry=[s.geometry().x(), s.geometry().y(), s.geometry().width(), s.geometry().height()],
                              dpr=s.devicePixelRatio()) for s in screens]))
        except OSError as exc:
            raise SystemExit(f"추적 기록 파일을 열 수 없습니다: {exc}") from exc
    tracker = Tracker(tuple(args.roi), make_detector, debug=args.debug_tracking or trace is not None,
                      camera_options=camera_options, preview_details=not args.camera_background)
    tracker.want_background = args.mouse
    tracker.want_preview = True
    tracker.start()
    background = None
    if args.mouse:
        from apps.camera_background import CameraBackground
        background = CameraBackground(screen)
    overlay = LaserOverlay(screen)
    if not args.camera_background:
        overlay.show()
    mouse_backend = None
    if args.mouse:
        from hybrid.windows_mouse import WindowsMouseBackend
        mouse_backend = WindowsMouseBackend(screen=screen)
    control = ControlWindow(tracker, overlay, tuple(args.roi), gate=not args.no_gate,
                            classic=args.detector in ("classic", "hybrid"), mouse_backend=mouse_backend, trace_writer=trace,
                            use_saved_calibration=not args.ignore_calibration, dpi_info=dpi_info,
                            allow_roi_edges=args.allow_roi_edges, camera_background=background,
                            preview_alignment=args.camera_background)
    # 최초 팀 UI처럼 오른쪽 아래에 작은 미리보기/상태 창을 둔다.
    avail = screen.availableGeometry()
    control_width, control_height = min(520, avail.width() - 32), min(360, avail.height() - 64)
    control.resize(control_width, control_height)
    control.move(avail.right() - control_width - 16, avail.bottom() - control_height - 48)
    control.show()

    # Qt 이벤트 루프 중에도 터미널 Ctrl+C 로 끌 수 있게
    signal.signal(signal.SIGINT, lambda *_: control.close())
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(200)

    code = app.exec()
    tracker.join(timeout=2)
    sys.exit(code)


if __name__ == "__main__":
    main()
