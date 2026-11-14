"""투명 오버레이로 슬라이드(PPT) 위에 레이저 포인터 점 띄우기.

- 화면 전체를 덮는 투명 창을 항상 맨 위에 띄우고, 마우스 클릭은 아래 창(PPT)으로 통과시킨다.
- 손끝 검출기: classic(직접 구현한 고전 영상처리, 기본) 또는 mediapipe(비교용 베이스라인).
- 검지 하나만 폈을 때만 점을 켜고(--no-gate 로 끔), 1€ 필터로 떨림을 줄인다.
- 카메라 좌표 -> 화면 좌표는 지금은 카메라 안의 사각형(ROI)을 화면 전체로 늘리는 선형 대응이다.
  9점 캘리브레이션이 들어오면 map_to_screen() 만 바꾸면 된다.

조작(컨트롤 창이 선택된 상태에서):
  q/ESC 종료, Space 레이저 켜기/끄기, p 미리보기, g 검지 조건 켜기/끄기
  (classic) b 배경 저장(손 빼고), s 피부색 샘플(하늘색 상자에 손바닥)
실행 예: python -m apps.overlay                       (classic, 주 모니터)
        python -m apps.overlay --detector mediapipe
        python -m apps.overlay --screen 1             (두 번째 모니터, 예: 프로젝터 확장 화면)
"""
import argparse
import math
import random
import signal
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPixmap, QRadialGradient
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QVBoxLayout, QWidget

from apps.common import (DEFAULT_REGION, POINT_ROI, SAMPLE_BOX, SKIN_PATH, draw_detection, norm_rect_px,
                         open_camera, proc_to_frame)
from pointer.detector import ClassicDetector
from pointer.filters import OneEuro2D
from pointer.segment import SkinModel

LOST_TIMEOUT = 0.15  # 손을 이 시간(s) 이상 못 찾으면 점을 서서히 끈다
SMOOTH_TIME = 0.06   # 스프링 평활 시간(s). 작을수록 빠르게 따라오고, 클수록 부드럽다
GLOW_RADIUS = 34     # 레이저 빛 번짐 반경(px)
PREVIEW_WIDTH = 960  # 미리보기 원본 폭. 창 크기에 맞춰 Qt 에서 축소/확대한다
# 1€ 필터(화면 px 단위). min_cutoff 를 낮추면 정지 시 떨림이 줄고, beta 를 높이면 빠른 움직임 지연이 준다
EURO_MIN_CUTOFF = 1.0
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

    def __init__(self, roi, make_detector):
        super().__init__(daemon=True)
        self.roi = roi
        self.make_detector = make_detector
        self.detector = None
        self.commands = []       # UI 스레드 -> 추적 스레드 요청("bg", "skin")
        self.bg_capturing = False
        self.active = False
        self.fingers = 0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.tip = None          # (x, y) 정규화 좌표, 좌우 반전된 화면 기준
        self.tip_time = 0.0
        self.preview = None      # 미리보기용 RGB 프레임
        self.fps = 0.0
        self.want_preview = True
        self.error = None

    def run(self):
        try:
            cap = open_camera()
            self.detector = self.make_detector()
        except Exception as e:  # 컨트롤 창에 에러를 띄우기 위해 보관
            self.error = str(e)
            return
        prev = time.perf_counter()
        classic = isinstance(self.detector, ClassicDetector)
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "프레임을 읽지 못했습니다."
                    break
                frame = np.ascontiguousarray(frame[:, ::-1])  # 거울 모드
                if classic:
                    self._handle_commands(frame)
                out = self.detector.detect(frame)

                now = time.perf_counter()
                fps = 0.9 * self.fps + 0.1 / max(now - prev, 1e-6)
                prev = now

                preview = self._draw_preview(frame, out, classic) if self.want_preview else None
                with self.lock:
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
                det.skin.save(SKIN_PATH)
        if self.bg_capturing and det.add_background(frame):
            self.bg_capturing = False

    def _draw_preview(self, frame, out, classic):
        h, w = frame.shape[:2]
        k = PREVIEW_WIDTH / w
        img = cv2.resize(frame, (PREVIEW_WIDTH, int(h * k)))
        ph, pw = img.shape[:2]
        p0, p1 = norm_rect_px(self.roi, pw, ph)
        cv2.rectangle(img, p0, p1, (0, 220, 255), 3)                 # 노란 ROI(화면 대응 영역)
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
            return self.tip, self.tip_time, self.active, self.preview, self.fps


def map_to_screen(tip, roi, width, height):
    """카메라 ROI 안의 정규화 좌표 -> 화면 픽셀. (2단계에서 캘리브레이션 결과로 교체)"""
    x0, y0, x1, y1 = roi
    u = min(max((tip[0] - x0) / (x1 - x0), 0.0), 1.0)
    v = min(max((tip[1] - y0) / (y1 - y0), 0.0), 1.0)
    return QPointF(u * width, v * height)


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

    def step(self, target, visible):
        """렌더 타이머마다 호출. target 쪽으로 부드럽게 이동하고 페이드를 갱신한다."""
        now = time.perf_counter()
        dt = min(now - self.last_t, 0.05)
        self.last_t = now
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
        return QRect(int(min(xs) - m), int(min(ys) - m),
                     int(max(xs) - min(xs) + 2 * m), int(max(ys) - min(ys) + 2 * m))

    def paintEvent(self, _):
        if self.pos is None or self.alpha <= 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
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

    def __init__(self, tracker, overlay, roi, gate=True, classic=True):
        super().__init__()
        self.tracker, self.overlay, self.roi = tracker, overlay, roi
        self.gate, self.classic = gate, classic
        self.euro = OneEuro2D(min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA)
        self.last_sample_t, self.target = None, None
        self.setWindowTitle("레이저 포인터 컨트롤 (q 종료, Space 켜기/끄기, p 미리보기, g 검지 조건"
                            + (", b 배경, s 피부색)" if classic else ")"))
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
            self.status.setText(f"에러: {self.tracker.error}")
            return
        tip, tip_time, active, preview, fps = self.tracker.latest()
        found = tip is not None and time.perf_counter() - tip_time < LOST_TIMEOUT
        visible = found and (active or not self.gate)
        if visible:
            if tip_time != self.last_sample_t:  # 새 카메라 샘플이 왔을 때만 필터 갱신
                self.last_sample_t = tip_time
                geo = self.overlay.geometry()
                raw = map_to_screen(tip, self.roi, geo.width(), geo.height())
                x, y = self.euro(raw.x(), raw.y(), tip_time)
                self.target = QPointF(x, y)
        else:
            self.euro.reset()
            self.target = None
        self.overlay.step(self.target, visible)

        if preview is not None and self.tracker.want_preview:
            h, w = preview.shape[:2]
            qimg = QImage(preview.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.video.setPixmap(pix)
        state = "켜짐" if self.overlay.enabled else "꺼짐"
        hand = ("검지 인식" if visible else "손 인식(검지만 세우면 켜짐)") if found else "손 없음"
        extra = ""
        if self.classic:
            det = self.tracker.detector
            bg = ("배경 저장 중..." if self.tracker.bg_capturing
                  else "배경 있음" if det is not None and det.bg.ready else "배경 없음(b)")
            extra = f" · {bg} · 손가락 {self.tracker.fingers}"
        gate = "검지 조건 켜짐" if self.gate else "검지 조건 꺼짐"
        self.status.setText(f"카메라 {fps:.1f} fps · {hand} · 레이저 {state} · {gate}{extra}\n"
                            f"노란 사각형 안에서 움직이면 화면 전체에 대응됩니다")

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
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
    args = ap.parse_args()

    if args.detector == "classic":
        def make_detector():
            det = ClassicDetector(region=tuple(args.region))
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
    tracker.start()
    overlay = LaserOverlay(screen)
    overlay.show()
    control = ControlWindow(tracker, overlay, tuple(args.roi), gate=not args.no_gate,
                            classic=args.detector == "classic")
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
