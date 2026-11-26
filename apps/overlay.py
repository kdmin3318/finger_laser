"""투명 오버레이로 슬라이드(PPT) 위에 레이저 포인터 점 띄우기.

- 화면 전체를 덮는 투명 창을 항상 맨 위에 띄우고, 마우스 클릭은 아래 창(PPT)으로 통과시킨다.
- 손끝 검출기: classic(직접 구현한 고전 영상처리, 기본) 또는 mediapipe(비교용 베이스라인).
- 검지 하나만 폈을 때만 점을 켜고(--no-gate 로 끔), 1€ 필터로 떨림을 줄인다.
- 카메라 좌표 -> 화면 좌표: 9점 캘리브레이션(c)을 했으면 그 호모그래피, 안 했으면
  카메라 안의 노란 사각형(ROI)을 화면 전체로 늘리는 선형 대응.

- (classic, 선택) --swipe: 손바닥을 편 채 좌우로 쓸어 슬라이드 넘기기(→/← 키 입력)
- (classic, 선택) --draw: 꼬집은 채로 움직여 판서, 주먹을 쥐고 있으면 전부 지우기

조작(컨트롤 창이 선택된 상태에서):
  q/ESC 종료, Space 레이저 켜기/끄기, p 미리보기, g 검지 조건 켜기/끄기
  c 9점 캘리브레이션 시작(진행 중 ESC 로 취소), x 캘리브레이션 지우기
  (classic) b 배경 저장(손 빼고), s 피부색 샘플(하늘색 상자에 손바닥)
  (--draw) e 판서 전부 지우기, z 되돌리기(마지막 선 또는 지우기)
실행 예: python -m apps.overlay                       (classic, 주 모니터)
        python -m apps.overlay --detector mediapipe
        python -m apps.overlay --screen 1             (두 번째 모니터, 예: 프로젝터 확장 화면)
        python -m apps.overlay --swipe keys --draw    (발표용: 스와이프 넘기기 + 판서)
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

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QVBoxLayout, QWidget

from apps.common import (DATA, DEFAULT_REGION, POINT_ROI, SAMPLE_BOX, SKIN_PATH, draw_detection, norm_rect_px,
                         open_camera, proc_to_frame)
from pointer.calib import HoldCollector, apply_homography, find_homography, grid_targets, reprojection_error
from pointer.detector import ClassicDetector
from pointer.draw import DrawGesture
from pointer.filters import OneEuro2D
from pointer.pinch import PinchFrame, PinchGesture
from pointer.segment import SkinModel
from pointer.swipe import SwipeFrame, SwipeGesture

LOST_TIMEOUT = 0.15  # 손을 이 시간(s) 이상 못 찾으면 점을 서서히 끈다
SMOOTH_TIME = 0.06   # 스프링 평활 시간(s). 작을수록 빠르게 따라오고, 클수록 부드럽다
GLOW_RADIUS = 34     # 레이저 빛 번짐 반경(px)
INK_COLOR = QColor(255, 214, 0)   # 판서 색(노랑): 빨간 레이저와 구별되고 흰/어두운 슬라이드 모두에서 보인다
INK_WIDTH = 6.0
INK_MIN_STEP = 1.5   # 펜이 이 거리(px)보다 덜 움직이면 점을 추가하지 않는다
SWIPE_MAX_AGE = 0.3  # 이보다 오래된 스와이프 이벤트(UI 멈춤 등)는 버린다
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

    def __init__(self, roi, make_detector, camera=0):
        super().__init__(daemon=True)
        self.roi = roi
        self.camera = camera
        self.make_detector = make_detector
        self.detector = None
        self.commands = []       # UI 스레드 -> 추적 스레드 요청("bg", "skin")
        self.bg_capturing = False
        self.active = False
        self.fingers = 0
        self.calib_cam_pts = None   # 캘리브레이션 때 모은 손끝 카메라 좌표(미리보기 표시용)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.tip = None          # (x, y) 정규화 좌표, 좌우 반전된 화면 기준
        self.tip_time = 0.0
        self.pinch_frame = None
        self.swipe = None        # SwipeGesture (--swipe 일 때만). 카메라 프레임마다 추적 스레드에서 갱신
        self.swipe_events = deque()
        self.preview = None      # 미리보기용 RGB 프레임
        self.fps = 0.0
        self.want_preview = True
        self.error = None
        self.recorder = None     # apps.diag.Recorder (진단 녹화 중일 때만)

    def run(self):
        try:
            cap = open_camera(self.camera)
            self.detector = self.make_detector()
        except Exception as e:  # 컨트롤 창에 에러를 띄우기 위해 보관
            self.error = str(e)
            return
        prev = time.perf_counter()
        classic = isinstance(self.detector, ClassicDetector)
        seq = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "프레임을 읽지 못했습니다."
                    break
                captured = time.perf_counter()
                seq += 1
                frame = np.ascontiguousarray(frame[:, ::-1])  # 거울 모드
                if classic:
                    self._handle_commands(frame)
                    recorder = self.recorder
                    if recorder is not None:
                        recorder.add(seq, captured, frame, self.detector)
                out = self.detector.detect(frame)

                now = time.perf_counter()
                fps = 0.9 * self.fps + 0.1 / max(now - prev, 1e-6)
                prev = now

                preview = self._draw_preview(frame, out, classic) if self.want_preview else None
                with self.lock:
                    if classic and self.detector.pinch:
                        self.pinch_frame = PinchFrame(seq, captured, out.palm,
                                                      out.tip_px if out.active else None, out.pair,
                                                      out.fingers, out.tip_px, out.open_hand)
                    if classic and self.swipe is not None:
                        width = out.raw_mask.shape[1] if out.raw_mask is not None else 0
                        swipe = self.swipe.update(SwipeFrame(seq, captured, out.palm, out.fingers, width,
                                                             out.open_hand))
                        if swipe is not None:
                            self.swipe_events.append((swipe, captured))
                    if out.tip is not None:
                        self.tip, self.tip_time = out.tip, now
                    self.active, self.fingers = out.active, out.fingers
                    self.fps = fps
                    self.preview = preview
        finally:
            if hasattr(self.detector, "close"):
                self.detector.close()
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
                SKIN_PATH.parent.mkdir(parents=True, exist_ok=True)
                det.skin.save(SKIN_PATH)
        if self.bg_capturing and det.add_background(frame):
            self.bg_capturing = False

    def _draw_preview(self, frame, out, classic):
        h, w = frame.shape[:2]
        k = PREVIEW_WIDTH / w
        img = cv2.resize(frame, (PREVIEW_WIDTH, int(h * k)))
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
        if classic:
            r0, r1 = norm_rect_px(self.detector.region, pw, ph)
            cv2.rectangle(img, r0, r1, (200, 200, 200), 1)          # 손 탐색 영역
            s0, s1 = norm_rect_px(SAMPLE_BOX, pw, ph)
            cv2.rectangle(img, s0, s1, (255, 255, 0), 2)            # 하늘색 피부 샘플 상자
            draw_detection(img, out, proc_to_frame(self.detector, frame.shape), scale_to_img=k)
        elif out.tip is not None:
            color = (0, 0, 255) if out.active else (120, 120, 255)
            cv2.circle(img, (int(out.tip[0] * pw), int(out.tip[1] * ph)), 10, color, -1)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def latest(self):
        with self.lock:
            return self.tip, self.tip_time, self.active, self.preview, self.fps, self.pinch_frame

    def pop_swipes(self):
        with self.lock:
            events, self.swipe_events = list(self.swipe_events), deque()
        return events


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
    if (d.get("width"), d.get("height")) != (width, height):
        print(f"저장된 캘리브레이션은 {d.get('width')}x{d.get('height')} 화면용이라 쓰지 않습니다.")
        return None, None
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
        self.setGeometry(screen.geometry())
        self.pos = None                  # 화면에 그려지는 (평활된) 위치
        self.vel = QPointF(0, 0)         # 스프링 평활용 속도(px/s)
        self.trail = deque(maxlen=10)    # 꼬리 잔상
        self.alpha = 0.0                 # 나타나기/사라지기 페이드
        self.enabled = True
        self.last_t = time.perf_counter()
        self.dirty = None                # 직전에 그린 영역(지울 때 필요)
        self.calib_view = None           # 캘리브레이션 중이면 표적/진행 상태(dict)
        self.strokes = []                # 판서: 선마다 QPointF 목록
        self.undo_stack = []             # ("stroke", None) 또는 ("clear", 지우기 전 선 목록)
        self.ink = None                  # 선을 미리 그려 두는 투명 이미지(매 프레임 다시 그리지 않게)
        self.drawing = False
        self.color = QColor(255, 20, 20)  # 레이저 색(메뉴바 앱 설정에서 바꾼다)
        self.size = 1.0                  # 레이저 크기 배율
        self.show_dot = True             # False 면 점만 숨긴다(판서 선, 캘리브레이션 화면은 그대로)
        self.ring = None                 # 점 둘레 표시: "ready" 조준 완료, "armed" 엄지 벌림 인식, "pen" 판서 중
        self.toast_text, self.toast_until = "", 0.0   # 화면 아래 잠깐 뜨는 안내

    # ---- 안내 문구 ----
    def toast(self, text, seconds=2.0):
        self.toast_text, self.toast_until = text, time.perf_counter() + seconds
        self.update(self._toast_rect())

    def _toast_rect(self):
        w = min(self.width() - 40, 1000)
        return QRect((self.width() - w) // 2, int(self.height() * 0.8), w, 104)   # 두 줄까지

    def _paint_toast(self):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont()
        font.setPointSize(20)
        font.setBold(True)
        p.setFont(font)
        area = QRectF(self._toast_rect())
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        box = p.boundingRect(area.adjusted(24, 0, -24, 0), flags, self.toast_text).adjusted(-24, -12, 24, 12)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 185))
        p.drawRoundedRect(box.intersected(area), 16, 16)
        p.setPen(QColor(255, 255, 255))
        p.drawText(area.adjusted(24, 0, -24, 0), flags, self.toast_text)
        p.end()

    # ---- 판서 ----
    def _ink_image(self):
        dpr = self.devicePixelRatioF()
        size = (round(self.width() * dpr), round(self.height() * dpr))
        if self.ink is None or (self.ink.width(), self.ink.height()) != size:
            self.ink = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
            self.ink.setDevicePixelRatio(dpr)
            self._redraw_ink()
        return self.ink

    def _ink_painter(self):
        p = QPainter(self._ink_image())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(INK_COLOR, INK_WIDTH, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        return p

    def _redraw_ink(self):
        self.ink.fill(Qt.GlobalColor.transparent)
        p = self._ink_painter()
        for stroke in self.strokes:
            if len(stroke) == 1:
                p.drawPoint(stroke[0])
            else:
                p.drawPolyline(stroke)
        p.end()
        self.update()

    def begin_stroke(self, pt):
        self.strokes.append([QPointF(pt)])
        self.undo_stack.append(("stroke", None))
        self.drawing = True
        p = self._ink_painter()
        p.drawPoint(pt)
        p.end()
        self._update_around(pt, pt)

    def extend_stroke(self, pt):
        if not self.drawing:
            return
        stroke = self.strokes[-1]
        last = stroke[-1]
        if math.hypot(pt.x() - last.x(), pt.y() - last.y()) < INK_MIN_STEP:
            return
        stroke.append(QPointF(pt))
        p = self._ink_painter()
        p.drawLine(QLineF(last, pt))
        p.end()
        self._update_around(last, pt)

    def end_stroke(self):
        self.drawing = False

    def clear_ink(self):
        if not self.strokes:
            return False
        self.undo_stack.append(("clear", self.strokes))
        self.strokes, self.drawing = [], False
        self._redraw_ink()
        return True

    def undo_ink(self):
        if not self.undo_stack:
            return False
        kind, before = self.undo_stack.pop()
        if kind == "clear":
            self.strokes = before
        elif self.strokes:
            self.strokes.pop()
        self.drawing = False
        self._redraw_ink()
        return True

    def _update_around(self, a, b):
        m = INK_WIDTH + 2
        self.update(QRect(int(min(a.x(), b.x()) - m), int(min(a.y(), b.y()) - m),
                          int(abs(a.x() - b.x()) + 2 * m), int(abs(a.y() - b.y()) + 2 * m)))

    def step(self, target, visible):
        """렌더 타이머마다 호출. target 쪽으로 부드럽게 이동하고 페이드를 갱신한다."""
        now = time.perf_counter()
        dt = min(now - self.last_t, 0.05)
        self.last_t = now
        if self.toast_text and now >= self.toast_until:
            self.toast_text = ""
            self.update(self._toast_rect())
        if target is not None:
            if self.pos is None or self.alpha < 0.05:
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
        m = GLOW_RADIUS * self.size * 1.1 + 4
        return QRect(int(min(xs) - m), int(min(ys) - m),
                     int(max(xs) - min(xs) + 2 * m), int(max(ys) - min(ys) + 2 * m))

    def paintEvent(self, e):
        if self.calib_view is not None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_calibration(p, self.calib_view)
            p.end()
            return
        if self.strokes:
            p = QPainter(self)
            r, ink = e.rect(), self._ink_image()
            dpr = ink.devicePixelRatio()
            p.drawImage(QRectF(r), ink,
                        QRectF(r.x() * dpr, r.y() * dpr, r.width() * dpr, r.height() * dpr))
            p.end()
        if self.toast_text and e.rect().intersects(self._toast_rect()):
            self._paint_toast()
        if self.pos is None or self.alpha <= 0.01 or not self.show_dot:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)  # 빛이 겹치면 더 밝게

        # 꼬리: 지나온 자리에 옅고 작은 빛을 남긴다
        n = len(self.trail)
        for i, pt in enumerate(list(self.trail)[:-1]):
            k = (i + 1) / n
            self._glow(p, pt, radius=(10 * k + 4) * self.size, strength=0.35 * k * k * self.alpha, core=False)

        # 본체: 미세하게 깜빡이는 빛 번짐 + 하얗게 타는 중심
        flicker = (1.0 + random.uniform(-0.06, 0.06)) * self.size
        self._glow(p, self.pos, radius=GLOW_RADIUS * flicker, strength=0.55 * self.alpha, core=False)
        self._glow(p, self.pos, radius=11 * flicker, strength=1.0 * self.alpha, core=True)
        if self.ring is not None:
            # 꼬집기 진행을 눈으로 알 수 있게: 얇은 고리(조준 완료) -> 굵은 고리(엄지 벌림 인식) -> 노란 고리(판서 중)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setBrush(Qt.BrushStyle.NoBrush)
            ring = QColor(INK_COLOR) if self.ring == "pen" else QColor(255, 255, 255)
            ring.setAlpha(int(235 * min(self.alpha, 1.0)))
            p.setPen(QPen(ring, 1.5 if self.ring == "ready" else 4))
            radius = (16 if self.ring == "pen" else 22) * self.size
            p.drawEllipse(self.pos, radius, radius)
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

    def _glow(self, p, center, radius, strength, core):
        g = QRadialGradient(center, radius)
        a = int(255 * min(strength, 1.0))
        r, gr, b = self.color.red(), self.color.green(), self.color.blue()
        if core:
            light = lambda c: c + (255 - c) * 2 // 5   # 중심 쪽은 색을 하얗게 섞는다
            g.setColorAt(0.0, QColor(255, 255, 255, a))
            g.setColorAt(0.35, QColor(light(r), light(gr), light(b), a))
            g.setColorAt(0.7, QColor(r, gr, b, int(a * 0.8)))
            g.setColorAt(1.0, QColor(r, gr, b, 0))
        else:
            g.setColorAt(0.0, QColor(r, gr, b, a))
            g.setColorAt(0.4, QColor(r, gr, b, int(a * 0.35)))
            g.setColorAt(1.0, QColor(r, gr, b, 0))
        p.setBrush(g)
        p.drawEllipse(center, radius, radius)


class ControlWindow(QWidget):
    """카메라 미리보기와 상태 표시. 이 창을 닫으면 전체가 종료된다."""

    def __init__(self, tracker, overlay, roi, gate=True, classic=True, pinch_mode="off",
                 swipe_mode="off", draw=False):
        super().__init__()
        self.tracker, self.overlay, self.roi = tracker, overlay, roi
        self.gate, self.classic = gate, classic
        self.pinch_mode = pinch_mode
        self.gesture = PinchGesture() if pinch_mode != "off" else None
        self.click_count = 0
        self.swipe_mode, self.swipe_count = swipe_mode, 0
        self.draw = DrawGesture() if draw else None   # 꼬집기 클릭과 동시에 쓰지 않는다(main 에서 막음)
        self.pen_offset = None
        self.euro = OneEuro2D(min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA)
        self.last_sample_t, self.target = None, None
        geo = overlay.geometry()
        self.homography, info = load_calibration(geo.width(), geo.height())
        self.calib_err = info["mean_err_px"] if info else None
        tracker.calib_cam_pts = info["cam"] if info else None
        self.cal = None                    # 캘리브레이션 진행 상태
        self.notice, self.notice_until = "", 0.0
        self.setWindowTitle("레이저 포인터 컨트롤 (q 종료, Space 켜기/끄기, p 미리보기, g 검지 조건, "
                            "c 캘리브레이션, x 캘리브레이션 지우기"
                            + (", b 배경, s 피부색" if classic else "")
                            + (", e 판서 지우기, z 되돌리기)" if draw else ")"))
        self.video = QLabel("카메라 준비 중...")
        # 창 크기를 바꾸면 미리보기도 비율을 유지하며 따라 커진다(최대화 가능)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setMinimumSize(320, 180)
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

    def tick(self):
        if self.tracker.error:
            self._cancel_pinch()
            self.status.setText(f"에러: {self.tracker.error}")
            return
        tip, tip_time, active, preview, fps, pinch_frame = self.tracker.latest()
        found = tip is not None and time.perf_counter() - tip_time < LOST_TIMEOUT
        visible = found and (active or not self.gate)
        if self.gesture:
            locked = self._pinch_step(pinch_frame)
        elif self.draw:
            locked = self._draw_step(pinch_frame, tip, tip_time, found)
        else:
            locked = False
        self._swipe_step()
        pinch = self.gesture or (self.draw.pinch if self.draw else None)
        if found and pinch is not None and pinch.tracking:
            visible = True   # 엄지를 벌린 채 조준하는 중: 손가락이 2개여도 점이 검지 끝을 따라간다
        self.overlay.ring = ("pen" if self.draw is not None and self.draw.pen
                             else None if pinch is None
                             else "armed" if pinch.phase != "aim"
                             else "ready" if pinch.aim_ready else None)
        if self.cal is not None:
            self._calibration_step(tip if visible else None, tip_time, found)
            visible = False
        if self.draw is not None and self.draw.pen:
            pass                            # 펜 위치는 _draw_step 이 target 으로 정했다
        elif visible and not locked:
            if tip_time != self.last_sample_t:  # 새 카메라 샘플이 왔을 때만 필터 갱신
                self.last_sample_t = tip_time
                geo = self.overlay.geometry()
                raw = map_to_screen(tip, self.roi, geo.width(), geo.height(), self.homography)
                x, y = self.euro(raw.x(), raw.y(), tip_time)
                self.target = QPointF(x, y)
        else:
            self.euro.reset()
            self.target = None
        self.overlay.step(self.target, visible or locked)

        if preview is not None and self.tracker.want_preview and self.isVisible():
            h, w = preview.shape[:2]
            qimg = QImage(preview.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.video.setPixmap(pix)
        state = "켜짐" if self.overlay.enabled else "꺼짐"
        hand = ("검지 인식" if visible else "손 인식(검지만 세우면 켜짐)") if found else "손 없음"
        if self.draw is not None and self.draw.pen:
            hand = "판서 중(엄지를 벌리면 펜 뗌)"
        elif locked:
            hand = "꼬집기 조준점 고정"
        extra = ""
        if self.classic:
            det = self.tracker.detector
            bg = ("배경 저장 중..." if self.tracker.bg_capturing
                  else "배경 있음" if det is not None and det.bg.ready else "배경 없음(b)")
            extra = f" · {bg} · 손가락 {self.tracker.fingers}"
        gate = "검지 조건 켜짐" if self.gate else "검지 조건 꺼짐"
        if self.gesture:
            mode = "모의" if self.pinch_mode == "mock" else "Windows 실제"
            extra += f" · {mode} 클릭 {self.click_count}회 ({self.gesture.phase})"
        if self.draw:
            extra += f" · 판서 {len(self.overlay.strokes)}획"
        if self.swipe_mode != "off":
            extra += f" · {'모의 ' if self.swipe_mode == 'mock' else ''}넘기기 {self.swipe_count}회"
        if self.homography is not None:
            mapping = f"캘리브레이션 사용 중(평균 오차 {self.calib_err:.0f}px, 초록 영역 = 화면 전체)"
        else:
            mapping = "캘리브레이션 없음(c): 노란 사각형 안에서 움직이면 화면 전체에 대응"
        notice = f"\n{self.notice}" if time.perf_counter() < self.notice_until else ""
        self.status.setText(f"카메라 {fps:.1f} fps · {hand} · 레이저 {state} · {gate}{extra}\n"
                            f"{mapping}{notice}")

    def _pinch_step(self, frame):
        overlay = self.overlay
        dot = (overlay.pos.x(), overlay.pos.y()) if overlay.pos is not None and overlay.alpha > 0.6 else None
        allowed = overlay.enabled and self.cal is None and not self.tracker.bg_capturing
        click = self.gesture.update(frame, time.perf_counter(), dot, allowed)
        if click is not None:
            # mapToGlobal 은 Qt 논리 좌표. Windows 입력은 창의 실제 클라이언트 픽셀로 별도 변환한다.
            point = QPoint(min(max(round(click[0]), 0), overlay.width() - 1),
                           min(max(round(click[1]), 0), overlay.height() - 1))
            where = overlay.mapToGlobal(point)
            if self.pinch_mode == "windows":
                from apps.win_click import left_click
                try:
                    left_click(int(overlay.winId()), click, (overlay.width(), overlay.height()))
                except (OSError, ValueError) as err:
                    self.pinch_mode, self.gesture = "off", None
                    self._notify(f"실제 클릭 중지: {err}", seconds=30)
                    return False
            self.click_count += 1
            mode = "모의" if self.pinch_mode == "mock" else "Windows 실제"
            self._notify(f"[{mode} 좌클릭 #{self.click_count}] {overlay.screen().name()} "
                         f"화면 ({point.x()}, {point.y()}) · 전역 Qt ({where.x()}, {where.y()})")
            return True
        return self.gesture.anchor is not None

    def _cancel_pinch(self):
        if self.gesture:
            self.gesture.cancel()
        if self.draw:
            if self.draw.pen:
                self._apply_draw_event(self.draw._pen_up())
            self.draw.pinch.cancel()

    # ---- 판서 ----
    def _draw_step(self, frame, tip, tip_time, found):
        overlay = self.overlay
        dot = (overlay.pos.x(), overlay.pos.y()) if overlay.pos is not None and overlay.alpha > 0.6 else None
        allowed = overlay.enabled and self.cal is None and not self.tracker.bg_capturing
        self._apply_draw_event(self.draw.update(frame, time.perf_counter(), dot, allowed))
        if self.draw.pen and found and tip_time != self.last_sample_t:
            self.last_sample_t = tip_time
            geo = overlay.geometry()
            raw = map_to_screen(tip, self.roi, geo.width(), geo.height(), self.homography)
            if self.pen_offset is None:
                # 꼬집은 손의 윤곽 끝은 조준하던 검지 끝과 다른 곳이다. 첫 샘플을 조준점에 맞춰 선이 튀지 않게
                self.pen_offset = self.target - raw
                self.euro.reset()
            x, y = self.euro(raw.x() + self.pen_offset.x(), raw.y() + self.pen_offset.y(), tip_time)
            x, y = min(max(x, 0.0), geo.width()), min(max(y, 0.0), geo.height())
            self.target = QPointF(x, y)
            overlay.extend_stroke(self.target)
        return self.draw.pen or self.draw.anchor is not None

    def _apply_draw_event(self, event):
        if event is None:
            return
        if event[0] == "down":
            self.target = QPointF(*event[1])
            self.pen_offset = None
            self.overlay.begin_stroke(self.target)
        elif event[0] == "up":
            self.overlay.end_stroke()
            self.euro.reset()
            self.target = None
        elif event[0] == "erase":
            if self.overlay.clear_ink():
                self._notify("판서를 모두 지웠습니다 (z 로 되돌리기)")

    # ---- 스와이프 ----
    def _swipe_step(self):
        events = self.tracker.pop_swipes()
        if self.swipe_mode == "off":
            return
        now = time.perf_counter()
        for direction, t in events:
            # 판서·캘리브레이션 중, 레이저를 끈 상태, 오래된 이벤트는 넘기지 않는다
            if (now - t > SWIPE_MAX_AGE or not self.overlay.enabled or self.cal is not None
                    or (self.draw is not None and self.draw.pen)):
                continue
            if self.swipe_mode == "keys":
                from apps.keys import press
                try:
                    press(direction)
                except (OSError, ValueError) as err:
                    self.swipe_mode = "off"
                    self._notify(f"슬라이드 넘기기 중지: {err}", seconds=30)
                    return
            self.swipe_count += 1
            label = "다음 →" if direction == "next" else "← 이전"
            mode = "모의 " if self.swipe_mode == "mock" else ""
            self._notify(f"[{mode}슬라이드 {label} #{self.swipe_count}]", seconds=2)

    # ---- 9점 캘리브레이션 ----
    def start_calibration(self):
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
        self._notify(message)

    def _restore_preview_points(self):
        """미리보기의 초록 영역을 지금 쓰는(저장된) 캘리브레이션 기준으로 되돌린다."""
        info = load_calibration(self.overlay.width(), self.overlay.height())[1]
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
        DATA.mkdir(parents=True, exist_ok=True)
        if not np.isfinite(err) or err > CALIB_MAX_ERR * diag:
            (DATA / "calibration_failed.json").write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
            self._restore_preview_points()
            self._notify(f"캘리브레이션 실패: 평균 오차 {err:.0f}px 가 너무 큽니다. 다시 해 주세요(c).")
            return
        self.homography, self.calib_err = h, err
        CALIB_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        self.tracker.calib_cam_pts = list(cal["cam"])
        self._notify(f"캘리브레이션 완료: 평균 오차 {err:.0f}px (저장됨)")

    def clear_calibration(self):
        self.homography, self.calib_err = None, None
        self.tracker.calib_cam_pts = None
        if CALIB_PATH.exists():
            CALIB_PATH.unlink()
        self._notify("캘리브레이션 지움: 노란 사각형 방식으로 돌아갑니다")

    def _notify(self, text, seconds=5):
        self.notice, self.notice_until = text, time.perf_counter() + seconds
        print(text, flush=True)

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key.Key_Escape, Qt.Key.Key_C, Qt.Key.Key_X, Qt.Key.Key_Space,
                 Qt.Key.Key_G, Qt.Key.Key_B, Qt.Key.Key_S, Qt.Key.Key_E, Qt.Key.Key_Z):
            self._cancel_pinch()
        if k == Qt.Key.Key_Escape and self.cal is not None:
            self.cancel_calibration()
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        elif k == Qt.Key.Key_C and self.cal is None:
            self.start_calibration()
        elif k == Qt.Key.Key_X and self.cal is None:
            self.clear_calibration()
        elif k == Qt.Key.Key_Space:
            self.overlay.enabled = not self.overlay.enabled
        elif k == Qt.Key.Key_P:
            self.tracker.want_preview = not self.tracker.want_preview
            if not self.tracker.want_preview:
                self.video.setText("미리보기 꺼짐 (p 로 다시 켜기)")
        elif k == Qt.Key.Key_G:
            self.gate = not self.gate
        elif self.classic and k == Qt.Key.Key_B:
            self.tracker.commands.append("bg")
        elif self.classic and k == Qt.Key.Key_S:
            self.tracker.commands.append("skin")
        elif self.draw and k == Qt.Key.Key_E:
            if self.overlay.clear_ink():
                self._notify("판서를 모두 지웠습니다 (z 로 되돌리기)")
        elif self.draw and k == Qt.Key.Key_Z:
            self.overlay.undo_ink()

    def closeEvent(self, e):
        self.tracker.stop_event.set()
        self.overlay.close()
        QApplication.quit()
        e.accept()


def main():
    ap = argparse.ArgumentParser(description="손끝 레이저 포인터 오버레이")
    ap.add_argument("--screen", type=int, default=None, help="오버레이를 띄울 모니터 번호 (기본: 주 모니터)")
    ap.add_argument("--roi", type=float, nargs=4, default=POINT_ROI,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="화면 전체에 대응시킬 카메라 영역(0~1 정규화, 미리보기의 노란 사각형)")
    ap.add_argument("--detector", choices=("classic", "mediapipe"), default="classic",
                    help="classic: 직접 구현(기본), mediapipe: 비교용 베이스라인")
    ap.add_argument("--region", type=float, nargs=4, default=DEFAULT_REGION, metavar=("X0", "Y0", "X1", "Y1"),
                    help="classic 검출기가 손을 찾는 카메라 영역(얼굴을 빼면 오검출이 준다)")
    ap.add_argument("--no-gate", action="store_true", help="검지 하나 조건 없이 손끝이 보이면 항상 표시")
    ap.add_argument("--pinch-click", choices=("off", "mock", "windows"), default="off",
                    help="classic 꼬집기 좌클릭: off(기본), mock(표시/기록만), windows(실측 뒤 실제 입력)")
    ap.add_argument("--swipe", choices=("off", "mock", "keys"), default="off",
                    help="손바닥을 편 채 좌우로 쓸어 슬라이드 넘기기: off(기본), mock(표시만), keys(→/← 키 입력)")
    ap.add_argument("--draw", action="store_true",
                    help="판서: 꼬집은 채로 움직이면 선, 엄지를 벌리면 펜 뗌, 주먹 유지하면 전부 지우기")
    args = ap.parse_args()
    gestures = args.pinch_click != "off" or args.swipe != "off" or args.draw
    if gestures and args.detector != "classic":
        ap.error("꼬집기 클릭, 스와이프, 판서는 classic 전용입니다 (MediaPipe는 비교용)")
    if args.draw and args.pinch_click != "off":
        ap.error("--draw 와 --pinch-click 은 같은 꼬집기 동작을 쓰므로 하나만 켜세요")
    if args.pinch_click == "windows" and sys.platform != "win32":
        ap.error("실제 클릭은 Windows 전용입니다. 모의 검증에는 --pinch-click mock 을 쓰세요.")

    if args.detector == "classic":
        def make_detector():
            det = ClassicDetector(region=tuple(args.region), pinch=args.pinch_click != "off" or args.draw)
            if SKIN_PATH.exists():
                det.skin = SkinModel.load(SKIN_PATH)
            return det
    else:
        def make_detector():
            from baseline.mediapipe_detector import MediaPipeDetector
            return MediaPipeDetector()

    app = QApplication(sys.argv)
    screens = QGuiApplication.screens()
    for i, s in enumerate(screens):
        g = s.geometry()
        print(f"모니터 {i}: {s.name()} {g.width()}x{g.height()} @({g.x()},{g.y()})", flush=True)
    screen = screens[args.screen] if args.screen is not None else QGuiApplication.primaryScreen()

    tracker = Tracker(tuple(args.roi), make_detector)
    if args.swipe != "off":
        tracker.swipe = SwipeGesture()
    tracker.start()
    overlay = LaserOverlay(screen)
    overlay.show()
    control = ControlWindow(tracker, overlay, tuple(args.roi), gate=not args.no_gate,
                            classic=args.detector == "classic", pinch_mode=args.pinch_click,
                            swipe_mode=args.swipe, draw=args.draw)
    # 슬라이드를 덜 가리도록 컨트롤 창은 화면 오른쪽 아래 구석에 작게
    avail = screen.availableGeometry()
    control.resize(520, 360)
    control.move(avail.right() - 520 - 16, avail.bottom() - 360 - 48)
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
