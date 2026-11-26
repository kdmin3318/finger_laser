"""메뉴바(macOS)·트레이(Windows) 앱: 창 없이 아이콘 하나로 손끝 레이저 포인터를 켜고 끈다.

- 메뉴: 상태, 레이저/슬라이드 넘기기/판서 켜기·끄기, 일시정지(⌃⌥P / Ctrl+Alt+P, 앱이 앞에 없어도 됨),
  배경 다시 저장, 다시 캘리브레이션, 설정, 처음 설정 마법사, 종료
- 설정 창: 카메라 선택과 미리보기, 포인터 색·크기, 떨림 보정, 꼬집기 민감도, 발표 화면, 로그인 시 자동 실행
- 첫 실행 마법사: 카메라·손쉬운 사용 권한 → 배경·피부색 → 9점 캘리브레이션 → 제스처 연습

검출과 제스처는 apps.overlay 의 Tracker, LaserOverlay, ControlWindow 를 그대로 쓴다(ControlWindow 는 숨겨서
상태 계산만 맡긴다). 운영체제별 기능(권한, 자동 실행, 전역 단축키)은 macOS 면 apps.macos, Windows 면
apps.winsys 가 같은 이름으로 제공한다. 실행: python -m apps.menubar
"""
import signal
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMenu, QPushButton, QSizePolicy, QSlider, QSystemTrayIcon, QVBoxLayout, QWidget,
                               QWizard, QWizardPage)

from apps import macos, winsys
from apps.common import DATA, DEFAULT_REGION, POINT_ROI, ROOT, SKIN_PATH
from apps.diag import Recorder
from apps.overlay import LOST_TIMEOUT, ControlWindow, LaserOverlay, Tracker, load_calibration
from apps.settings import LASER_COLORS, Settings, euro_params, pinch_close_ratio
from pointer.detector import ClassicDetector
from pointer.draw import DrawGesture
from pointer.filters import OneEuro2D
from pointer.segment import SkinModel
from pointer.swipe import SwipeGesture

system = winsys if sys.platform == "win32" else macos   # 운영체제별 기능
APP_NAME = "Finger Laser"
HOTKEY_TEXT = system.HOTKEY_TEXT
IS_WIN = sys.platform == "win32"
CAMERA_RETRY = 3.0      # 카메라가 안 열렸을 때 다시 시도하는 간격(s)
# 진단 녹화 순서: (시작 시각 s, 화면 안내). 마지막 항목의 시각에 녹화를 끝낸다
DIAG_STEPS = ((0, "녹화 중 1/5 · 손을 카메라 밖에 두고 기다리세요"),
              (2, "녹화 중 2/5 · 검지 하나만 세워 화면 여기저기를 가리키세요"),
              (6, "녹화 중 3/5 · 검지를 세운 채 엄지를 벌리고, 검지를 접어 엄지에 붙이기 (3번, 천천히)"),
              (12, "녹화 중 4/5 · 손가락을 모두 펴고 좌우로 쓸어 넘기기 (3번)"),
              (17, "녹화 중 5/5 · 주먹을 쥐고 유지"),
              (20, ""))
DIAG_COUNTDOWN = 3


def make_detector():
    det = ClassicDetector(region=DEFAULT_REGION, pinch=True)   # 판서를 켜고 끌 수 있게 항상 두 끝도 찾는다
    if SKIN_PATH.exists():
        det.skin = SkinModel.load(SKIN_PATH)
    return det


def tray_icon(paused=False, mask=not IS_WIN):
    """레이저 점 아이콘. 일시정지면 빈 원.

    macOS 메뉴바는 흑백(template) 아이콘을 쓴다. Windows 트레이는 작업 표시줄이 어둡거나 밝을 수 있어
    흰 테두리 + 빨간 점으로 그린다.
    """
    size = 44   # 레티나 22pt, Windows 는 Qt 가 16/24/32px 로 줄인다
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    ring = Qt.GlobalColor.black if mask else QColor(255, 255, 255)
    if not mask:   # 밝은 작업 표시줄에서도 보이게 바깥에 어두운 테두리
        p.setPen(QPen(QColor(40, 40, 40), 8))
        p.drawEllipse(6, 6, 32, 32)
    p.setPen(QPen(ring, 4))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(6, 6, 32, 32)
    if not paused:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(Qt.GlobalColor.black if mask else QColor(255, 20, 20))
        p.drawEllipse(14, 14, 16, 16)
    p.end()
    pix.setDevicePixelRatio(2)
    icon = QIcon(pix)
    icon.setIsMask(mask)
    return icon


class Controller(ControlWindow):
    """숨겨진 ControlWindow. 알림을 메뉴에도 보여 주려고 _notify 만 가로챈다."""

    def __init__(self, tracker, overlay, on_notice):
        super().__init__(tracker, overlay, POINT_ROI, gate=True, classic=True)
        self.on_notice = on_notice

    def _notify(self, text, seconds=5):
        super()._notify(text, seconds)
        self.on_notice(text, seconds)

    def tick(self):
        recorder, overlay = self.tracker.recorder, self.overlay
        if recorder is None:
            return super().tick()
        # 제스처 판정은 이 틱에서 새 검출 결과를 반영하기 전의 점 위치를 쓴다. 같은 값을 남긴다
        dot = (overlay.pos.x(), overlay.pos.y()) if overlay.pos is not None else None
        alpha = overlay.alpha
        frame = self.tracker.latest()[5]
        super().tick()
        pinch = self.draw.pinch if self.draw is not None else None
        recorder.add_ui(time.perf_counter(), frame.seq if frame is not None else None, dot, alpha,
                        overlay.enabled, self.draw is not None and self.draw.pen,
                        pinch.phase if pinch is not None else "")


class MenuBarApp(QObject):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.settings = Settings.load()
        self.practice = False           # 마법사 연습 중에는 슬라이드 키를 실제로 보내지 않는다
        self.preview_users = 0
        self.bg_requested = False
        self.last_retry = time.perf_counter()
        self.notice, self.notice_until = "", 0.0
        self.settings_window = self.wizard = None
        self.diag_timers, self.diag_saved = [], None

        self.overlay = LaserOverlay(self._screen())
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.overlay.show()
        system.float_over_fullscreen(self.overlay.winId())
        self.tracker = self._new_tracker()
        self.controller = Controller(self.tracker, self.overlay, self._on_notice)
        self.apply_settings()

        self.icons = {False: tray_icon(False), True: tray_icon(True)}
        self.tray = QSystemTrayIcon(self.icons[False], self)
        self.tray.setToolTip(APP_NAME)
        self.menu = QMenu()
        self._build_menu()
        self.tray.setContextMenu(self.menu)
        if IS_WIN:   # Windows 트레이는 기본으로 우클릭에만 메뉴가 뜬다. 좌클릭에도 띄운다
            self.tray.activated.connect(self._tray_clicked)
        self.tray.show()

        self.hotkeys = system.GlobalHotKeys()
        self.hotkey_ok = self.hotkeys.register(system.KEY_P, system.CONTROL | system.OPTION, self.toggle_pause)
        if not self.hotkey_ok:
            self.pause_action.setText("일시정지")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(300)
        if not self.settings.onboarded:
            QTimer.singleShot(500, self.show_wizard)

    def _tray_clicked(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.refresh()
            self.menu.popup(QCursor.pos())

    # ---- 구성 요소 ----
    def _screen(self):
        for s in QGuiApplication.screens():
            if s.name() == self.settings.screen:
                return s
        return QGuiApplication.primaryScreen()

    def _new_tracker(self, old=None):
        tracker = Tracker(POINT_ROI, make_detector, camera=self.settings.camera)
        tracker.want_preview = self.preview_users > 0
        if old is not None:
            tracker.calib_cam_pts = old.calib_cam_pts
        if self.settings.swipe:
            tracker.swipe = SwipeGesture()
        tracker.start()
        self.bg_requested = False
        return tracker

    def restart_camera(self):
        old = self.tracker
        self.controller._cancel_pinch()
        old.stop_event.set()
        old.join(timeout=2)
        self.tracker = self._new_tracker(old)
        self.controller.tracker = self.tracker
        self.last_retry = time.perf_counter()

    def apply_settings(self):
        """설정 값을 오버레이와 제스처에 반영한다(재시작 없이)."""
        st, c, ov = self.settings, self.controller, self.overlay
        ov.color = QColor(st.laser_color)
        ov.size = st.laser_size
        ov.show_dot = st.laser
        cutoff, beta = euro_params(st.smoothing)
        c.euro = OneEuro2D(min_cutoff=cutoff, beta=beta)
        want_draw = st.draw and st.laser
        if want_draw and c.draw is None:
            c.draw = DrawGesture()
        elif not want_draw and c.draw is not None:
            c._cancel_pinch()
            c.draw = None
        if c.draw is not None:
            c.draw.pinch.CLOSE = pinch_close_ratio(st.pinch_sensitivity)
        c.swipe_mode = self._swipe_mode()
        with self.tracker.lock:
            if st.swipe and self.tracker.swipe is None:
                self.tracker.swipe = SwipeGesture()
            elif not st.swipe:
                self.tracker.swipe = None

    def _swipe_mode(self):
        """키를 보낼 수 없으면(연습 중, 손쉬운 사용 권한 없음) 인식만 하고 화면에 알린다."""
        if not self.settings.swipe:
            return "off"
        return "mock" if self.practice or not system.accessibility_trusted() else "keys"

    def set_screen(self, name):
        self.settings.screen = name
        self.overlay.setGeometry(self._screen().geometry())
        c = self.controller
        c._cancel_pinch()
        c.homography, info = load_calibration(self.overlay.width(), self.overlay.height())
        c.calib_err = info["mean_err_px"] if info else None
        self.tracker.calib_cam_pts = info["cam"] if info else None

    def use_preview(self, on):
        self.preview_users = max(0, self.preview_users + (1 if on else -1))
        self.tracker.want_preview = self.preview_users > 0

    # ---- 메뉴 ----
    def _build_menu(self):
        m = self.menu
        self.status_action = m.addAction("카메라 준비 중...")
        self.status_action.setEnabled(False)
        self.notice_action = m.addAction("")
        self.notice_action.setEnabled(False)
        self.notice_action.setVisible(False)
        m.addSeparator()
        self.laser_action = self._toggle("레이저 포인터", "laser")
        self.swipe_action = self._toggle("슬라이드 넘기기 (손바닥 스와이프)", "swipe")
        self.draw_action = self._toggle("판서 (꼬집어서 그리기)", "draw")
        self.undo_action = m.addAction("판서 되돌리기", lambda: self.overlay.undo_ink())
        self.clear_action = m.addAction("판서 모두 지우기", lambda: self.overlay.clear_ink())
        m.addSeparator()
        self.pause_action = m.addAction(f"일시정지\t{HOTKEY_TEXT}", self.toggle_pause)
        self.pause_action.setCheckable(True)
        m.addSeparator()
        m.addAction("배경 다시 저장 (손을 화면 밖으로)", self.capture_background)
        self.calib_action = m.addAction("다시 캘리브레이션", self.toggle_calibration)
        m.addAction("설정...", self.show_settings)
        m.addAction("처음 설정 마법사...", self.show_wizard)
        self.diag_action = m.addAction("진단 녹화 (제스처가 안 될 때, 20초)", self.start_diagnostics)
        m.addSeparator()
        m.addAction(f"{APP_NAME} 종료", self.quit)
        m.aboutToShow.connect(self.refresh)

    def _toggle(self, text, key):
        action = self.menu.addAction(text)
        action.setCheckable(True)
        action.setChecked(getattr(self.settings, key))
        action.toggled.connect(lambda on, k=key: self.set_option(k, on))
        return action

    def set_option(self, key, on):
        if getattr(self.settings, key) == on:
            return
        setattr(self.settings, key, on)
        if key == "swipe" and on and not system.accessibility_trusted():
            system.accessibility_trusted(prompt=True)
            self._on_notice("슬라이드 넘기기는 손쉬운 사용 권한이 필요합니다. 허용한 뒤 다시 켜 주세요.", 15)
        self.settings.save()
        self.apply_settings()
        self.refresh()

    def toggle_pause(self):
        c = self.controller
        if c.cal is not None:            # 캘리브레이션 중에는 단축키가 취소 역할
            c.cancel_calibration()
            return
        c._cancel_pinch()
        self.overlay.enabled = not self.overlay.enabled
        self.refresh()

    def toggle_calibration(self):
        c = self.controller
        if c.cal is not None:
            c.cancel_calibration()
        else:
            c._cancel_pinch()
            self.overlay.enabled = True
            c.start_calibration()
        self.refresh()

    def capture_background(self, delay=2.0):
        self._on_notice(f"{delay:.0f}초 뒤 배경을 저장합니다. 손을 카메라 밖으로 빼 주세요.", delay + 2)
        QTimer.singleShot(int(delay * 1000), lambda: self.tracker.commands.append("bg"))

    def capture_skin(self):
        self.tracker.commands.append("skin")
        self._on_notice("피부색을 저장했습니다.", 4)

    def _on_notice(self, text, seconds=5):
        if text.startswith("[모의 슬라이드") and not self.practice:
            text += " · 손쉬운 사용 권한이 없어 키는 보내지 못했습니다"
        self.notice, self.notice_until = text, time.perf_counter() + seconds
        if not self.diag_timers:                     # 진단 녹화 중에는 순서 안내를 가리지 않는다
            self.overlay.toast(text, min(seconds, 6))    # 메뉴를 열지 않아도 화면에서 보이게
        self.refresh()

    # ---- 진단 녹화 ----
    def start_diagnostics(self):
        """정해진 순서로 제스처를 시키며 검출기 입력을 녹화한다(apps.diag). 인식이 안 되는 원인을 찾는 용도."""
        if self.diag_timers or self.tracker.recorder is not None:
            return
        if self.tracker.error or self.tracker.detector is None:
            self._on_notice("카메라가 준비되지 않아 녹화할 수 없습니다.")
            return
        c = self.controller
        if c.cal is not None:
            c.cancel_calibration()
        self.overlay.enabled = True
        saved = (self.settings.laser, self.settings.swipe, self.settings.draw)
        self.settings.laser = self.settings.swipe = self.settings.draw = True
        self.practice = True                      # 녹화 중에는 슬라이드 키를 보내지 않는다
        self.apply_settings()
        geo = self.overlay.geometry()
        recorder = Recorder(dict(settings=vars(self.settings).copy(), screen=[geo.width(), geo.height()],
                                 roi=list(POINT_ROI), platform=sys.platform, steps=[t for _, t in DIAG_STEPS],
                                 homography=None if c.homography is None else c.homography.tolist()))
        self.diag_action.setEnabled(False)
        self.overlay.toast(f"{DIAG_COUNTDOWN}초 뒤 녹화를 시작합니다 · 손을 카메라 밖으로 빼 주세요", DIAG_COUNTDOWN)

        def step(index):
            if index == 0:
                self.tracker.recorder = recorder
            recorder.label = index
            if index == len(DIAG_STEPS) - 1:
                self._finish_diagnostics(recorder, saved)
            else:
                seconds = DIAG_STEPS[index + 1][0] - DIAG_STEPS[index][0]
                self.overlay.toast(DIAG_STEPS[index][1], seconds + 1)

        for i, (start, _) in enumerate(DIAG_STEPS):
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda i=i: step(i))
            timer.start((DIAG_COUNTDOWN + start) * 1000)
            self.diag_timers.append(timer)

    def _finish_diagnostics(self, recorder, saved):
        self.tracker.recorder = None
        self.diag_timers = []
        self.settings.laser, self.settings.swipe, self.settings.draw = saved
        self.practice = False
        self.apply_settings()
        self.overlay.toast("저장하는 중...", 30)
        path = DATA / "diagnostics" / time.strftime("diag_%Y%m%d_%H%M%S.npz")

        def save():
            time.sleep(0.3)                        # 추적 스레드가 처리 중이던 마지막 프레임까지 기다린다
            try:
                self.diag_saved = recorder.save(path)
            except Exception as err:               # 저장 실패도 화면에 알려야 한다
                self.diag_saved = err

        threading.Thread(target=save, daemon=True).start()

    def _report_diagnostics(self):
        result, self.diag_saved = self.diag_saved, None
        self.diag_action.setEnabled(True)
        if isinstance(result, Exception):
            self._on_notice(f"진단 녹화 저장 실패: {result}", 10)
            return
        self._on_notice(f"진단 녹화 저장됨: {result.name} ({system.FILE_MANAGER} 에 표시했습니다)", 8)
        system.reveal(result)

    def status_text(self):
        t = self.tracker
        tip, tip_time, active, _, fps, _ = t.latest()
        if t.error:
            status = system.camera_status()
            if status in (0, 1, 2):
                return f"카메라 권한 {system.CAMERA_STATUS[status]}: {system.CAMERA_HELP}"
            return f"오류: {t.error}"
        if fps < 0.5:
            return "카메라 준비 중..."
        if t.recorder is not None or self.diag_timers:
            return "진단 녹화 중..."
        if self.controller.cal is not None:
            return f"캘리브레이션 중 ({HOTKEY_TEXT} 또는 메뉴에서 취소)"
        if not self.overlay.enabled:
            return "일시정지됨"
        if t.bg_capturing:
            return "배경 저장 중... 손을 빼 주세요"
        found = tip is not None and time.perf_counter() - tip_time < LOST_TIMEOUT
        hand = "검지 인식" if found and active else ("손 인식" if found else "손 없음")
        if self.controller.draw is not None and self.controller.draw.pen:
            hand = "판서 중"
        if self.settings.swipe and not self.practice and not system.accessibility_trusted():
            return f"작동 중 · {hand} · 넘기기는 손쉬운 사용 권한 필요"
        return f"작동 중 · {hand} · {fps:.0f} fps"

    def refresh(self):
        t, now = self.tracker, time.perf_counter()
        # 카메라가 열리면 처음 한 번 배경을 자동으로 저장한다(배경이 없으면 오검출이 많다)
        if not self.bg_requested and t.fps > 0.5 and t.detector is not None:
            self.bg_requested = True
            if not t.detector.bg.ready:
                t.commands.append("bg")
        # 처음 실행 때 macOS 가 카메라 권한을 묻는 동안 열기에 실패한다. 허용되면 다시 연다
        if t.error and now - self.last_retry > CAMERA_RETRY and system.camera_status() in (3, None):
            if not t.is_alive():
                self.restart_camera()
        if self.diag_saved is not None:
            self._report_diagnostics()
        self.controller.swipe_mode = self._swipe_mode()   # 손쉬운 사용 권한이 바뀌면 바로 따라간다
        self.status_action.setText(self.status_text())
        notice = self.notice if now < self.notice_until else ""
        self.notice_action.setText(notice)
        self.notice_action.setVisible(bool(notice))
        st = self.settings
        for action, key in ((self.laser_action, "laser"), (self.swipe_action, "swipe"), (self.draw_action, "draw")):
            action.blockSignals(True)
            action.setChecked(getattr(st, key))
            action.blockSignals(False)
        self.draw_action.setEnabled(st.laser)
        self.undo_action.setEnabled(bool(self.overlay.undo_stack))
        self.clear_action.setEnabled(bool(self.overlay.strokes))
        self.pause_action.setChecked(not self.overlay.enabled)
        self.calib_action.setText("캘리브레이션 취소" if self.controller.cal is not None else "다시 캘리브레이션")
        paused = not self.overlay.enabled
        if IS_WIN and self.overlay.isVisible():   # 슬라이드쇼가 앞으로 와도 오버레이가 가려지지 않게 다시 올린다
            system.float_over_fullscreen(self.overlay.winId())
        if paused != getattr(self, "shown_paused", False):
            self.shown_paused = paused
            self.tray.setIcon(self.icons[paused])

    # ---- 창 ----
    def show_settings(self):
        if self.settings_window is None:
            self.settings_window = SettingsWindow(self)
        _bring_up(self.settings_window)

    def show_wizard(self):
        if self.wizard is None:
            self.wizard = SetupWizard(self)
        self.wizard.restart()
        _bring_up(self.wizard)

    def quit(self):
        if hasattr(self.hotkeys, "unregister_all"):
            self.hotkeys.unregister_all()
        self.tray.hide()
        self.controller.close()   # 추적 스레드 중지, 오버레이 닫기, 앱 종료


def _bring_up(window):
    window.show()
    window.raise_()
    window.activateWindow()


class Preview(QLabel):
    """카메라 미리보기(검출 결과 포함). 보일 때만 추적 스레드가 미리보기를 만든다."""

    def __init__(self, app, min_w=480):
        super().__init__("카메라 준비 중...")
        self.app = app
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(min_w, min_w * 9 // 16)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #111; color: #ccc;")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, e):
        self.app.use_preview(True)
        self.timer.start(50)
        super().showEvent(e)

    def hideEvent(self, e):
        self.app.use_preview(False)
        self.timer.stop()
        super().hideEvent(e)

    def refresh(self):
        t = self.app.tracker
        preview = t.latest()[3]
        if t.error:
            self.setText(self.app.status_text())
            return
        if preview is None:
            return
        h, w = preview.shape[:2]
        img = QImage(preview.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))


def _slider(lo, hi, value, on_change):
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.valueChanged.connect(on_change)
    return s


def _hint(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: gray;")
    return label


class SettingsWindow(QWidget):
    def __init__(self, app):
        super().__init__(None, Qt.WindowType.Window)
        self.app = app
        st = app.settings
        self.setWindowTitle(f"{APP_NAME} 설정")

        self.preview = Preview(app)
        hand = QGroupBox("손 인식")
        hl = QVBoxLayout(hand)
        hl.addWidget(_hint("회색 박스 안에서 오른손 검지만 세웁니다. 자리나 조명이 바뀌면 다시 저장하세요."))
        row = QHBoxLayout()
        row.addWidget(QPushButton("배경 저장 (2초 뒤)", clicked=lambda: app.capture_background()))
        row.addWidget(QPushButton("피부색 저장 (하늘색 상자에 손바닥)", clicked=app.capture_skin))
        row.addWidget(QPushButton("캘리브레이션", clicked=app.toggle_calibration))
        hl.addLayout(row)
        left = QVBoxLayout()
        left.addWidget(self.preview, 1)
        left.addWidget(hand)

        form = QFormLayout()
        self.camera = QComboBox()
        self.camera.addItems([f"카메라 {i}" + (" (기본 내장)" if i == 0 else "") for i in range(4)])
        self.camera.setCurrentIndex(min(st.camera, 3))
        self.camera.currentIndexChanged.connect(self._camera)
        form.addRow("카메라", self.camera)

        self.screen = QComboBox()
        self.screen.addItem("주 모니터", "")
        for s in QGuiApplication.screens():
            g = s.geometry()
            self.screen.addItem(f"{s.name()} ({g.width()}x{g.height()})", s.name())
        self.screen.setCurrentIndex(max(self.screen.findData(st.screen), 0))
        self.screen.currentIndexChanged.connect(self._screen)
        form.addRow("발표 화면", self.screen)

        self.color = QComboBox()
        for name, value in LASER_COLORS.items():
            self.color.addItem(name, value)
        self.color.setCurrentIndex(max(self.color.findData(st.laser_color), 0))
        self.color.currentIndexChanged.connect(lambda i: self._set("laser_color", self.color.itemData(i)))
        form.addRow("포인터 색", self.color)
        form.addRow("포인터 크기", _slider(6, 20, round(st.laser_size * 10),
                                      lambda v: self._set("laser_size", v / 10)))
        form.addRow("떨림 보정", _slider(1, 10, st.smoothing, lambda v: self._set("smoothing", v)))
        form.addRow("", _hint("높일수록 점이 덜 떨리지만 조금 늦게 따라옵니다."))
        form.addRow("꼬집기 민감도", _slider(1, 10, st.pinch_sensitivity,
                                        lambda v: self._set("pinch_sensitivity", v)))
        form.addRow("", _hint("높일수록 검지를 덜 접어도 붙인 것으로 봅니다. 오작동이 늘 수 있습니다."))
        self.autostart = QCheckBox("로그인할 때 자동으로 실행")
        self.autostart.setChecked(system.autostart_enabled())
        self.autostart.toggled.connect(lambda on: system.set_autostart(on, ROOT))
        form.addRow("", self.autostart)
        form.addRow("", _hint(f"일시정지 단축키: {HOTKEY_TEXT} (다른 앱을 보고 있어도 동작)"
                              if app.hotkey_ok else "전역 단축키를 등록하지 못했습니다. 메뉴에서 일시정지하세요."))
        right = QWidget()
        right.setLayout(form)
        right.setFixedWidth(360)

        lay = QHBoxLayout(self)
        lay.addLayout(left, 1)
        lay.addWidget(right)
        self.resize(1000, 520)

    def _set(self, key, value):
        setattr(self.app.settings, key, value)
        self.app.settings.save()
        self.app.apply_settings()

    def _camera(self, index):
        self._set("camera", index)
        self.app.restart_camera()

    def _screen(self, index):
        self.app.set_screen(self.screen.itemData(index))
        self.app.settings.save()


class StatusPage(QWizardPage):
    """주기적으로 update_status() 를 부르는 마법사 페이지."""

    def __init__(self, app, title, subtitle):
        super().__init__()
        self.app = app
        self.setTitle(title)
        self.setSubTitle(subtitle)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_status)

    def initializePage(self):
        self.timer.start(200)
        self.update_status()

    def cleanupPage(self):
        self.timer.stop()

    def update_status(self):
        pass


class PermissionPage(StatusPage):
    def __init__(self, app):
        super().__init__(app, "1. 권한", "카메라는 꼭 필요하고, 손쉬운 사용은 슬라이드 넘기기(→/← 키)에만 필요합니다."
                         if system.NEEDS_KEY_PERMISSION else "카메라를 엽니다. 슬라이드 넘기기(→/← 키)는 따로 권한이 필요 없습니다.")
        lay = QVBoxLayout(self)
        self.camera = QLabel()
        self.camera.setWordWrap(True)
        lay.addWidget(QLabel("<b>카메라</b>"))
        lay.addWidget(self.camera)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Windows 카메라 설정 열기" if IS_WIN else "시스템 설정 열기",
                                  clicked=lambda: system.open_settings("camera")))
        row.addWidget(QPushButton("카메라 다시 연결", clicked=app.restart_camera))
        row.addStretch()
        lay.addLayout(row)
        self.access = QLabel()
        if not system.NEEDS_KEY_PERMISSION:
            lay.addWidget(_hint("카메라가 안 열리면 다른 앱(Zoom, Teams, 카메라 앱)이 쓰고 있지 않은지 확인하고, "
                                f"{system.CAMERA_HELP}에서 '데스크톱 앱이 카메라에 액세스하도록 허용'을 켜 주세요. "
                                "PowerPoint 를 관리자 권한으로 실행하면 넘기기 키가 가지 않습니다."))
            lay.addStretch()
            return
        lay.addSpacing(16)
        lay.addWidget(QLabel("<b>손쉬운 사용 (선택)</b>"))
        lay.addWidget(self.access)
        row = QHBoxLayout()
        row.addWidget(QPushButton("권한 요청", clicked=lambda: macos.accessibility_trusted(prompt=True)))
        row.addWidget(QPushButton("시스템 설정 열기", clicked=lambda: macos.open_settings("accessibility")))
        row.addStretch()
        lay.addLayout(row)
        lay.addWidget(_hint("앱을 다시 빌드하면 macOS 가 다른 앱으로 보고 권한을 다시 물을 수 있습니다. "
                            "목록에 예전 항목이 있으면 지우고 다시 허용하세요."))
        lay.addStretch()

    def update_status(self):
        t = self.app.tracker
        status = system.camera_status()
        if t.fps > 0.5 and not t.error:
            text = f"✅ 카메라 사용 중 ({t.fps:.0f} fps)"
        elif status in (1, 2):
            text = (f"❌ 카메라 접근이 꺼져 있습니다. {system.CAMERA_HELP}에서 켜 주세요." if IS_WIN
                    else "❌ 카메라 권한이 거부되었습니다. 시스템 설정에서 Finger Laser 를 켜 주세요.")
        elif t.error:
            text = f"⏳ {self.app.status_text()} (허용하면 자동으로 다시 엽니다)"
        else:
            text = "⏳ 카메라 여는 중... 권한을 묻는 창이 뜨면 허용을 눌러 주세요."
        self.camera.setText(text)
        if not system.NEEDS_KEY_PERMISSION:
            return
        self.access.setText("✅ 허용됨" if macos.accessibility_trusted()
                            else "아직 허용 안 됨. 슬라이드 넘기기를 쓰려면 허용하세요.")


class HandPage(StatusPage):
    def __init__(self, app):
        super().__init__(app, "2. 손 인식 준비",
                         "오른손을 얼굴 오른쪽 옆(회색 박스)에 둡니다. 배경과 피부색을 저장하면 인식이 훨씬 안정됩니다.")
        lay = QVBoxLayout(self)
        lay.addWidget(Preview(app, 520), 1)
        row = QHBoxLayout()
        row.addWidget(QPushButton("① 손을 빼고 배경 저장 (2초 뒤)", clicked=lambda: app.capture_background()))
        row.addWidget(QPushButton("② 하늘색 상자에 손바닥 대고 피부색 저장", clicked=app.capture_skin))
        lay.addLayout(row)
        self.status = QLabel()
        lay.addWidget(self.status)

    def update_status(self):
        t = self.app.tracker
        det = t.detector
        bg = ("저장 중..." if t.bg_capturing else "✅ 저장됨" if det is not None and det.bg.ready else "아직 없음")
        skin = "✅ 저장됨" if SKIN_PATH.exists() else "아직 없음(기본 피부색 사용)"
        self.status.setText(f"배경: {bg}   ·   피부색: {skin}   ·   손가락 {t.fingers}개 인식")


class CalibrationPage(StatusPage):
    def __init__(self, app):
        super().__init__(app, "3. 화면 맞추기 (9점 캘리브레이션)",
                         "화면에 표적이 하나씩 뜹니다. 검지로 빨간 점을 가리키고 1초 멈추면 다음 표적으로 넘어갑니다.")
        lay = QVBoxLayout(self)
        self.button = QPushButton("캘리브레이션 시작", clicked=app.toggle_calibration)
        lay.addWidget(self.button)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addWidget(_hint("건너뛰어도 됩니다. 그때는 미리보기의 노란 사각형 안의 움직임이 화면 전체에 대응합니다."))
        lay.addStretch()

    def update_status(self):
        c = self.app.controller
        if c.cal is not None:
            self.button.setText("캘리브레이션 취소")
            self.status.setText(f"진행 중: {len(c.cal['cam'])} / {len(c.cal['targets'])}")
        else:
            self.button.setText("다시 캘리브레이션" if c.homography is not None else "캘리브레이션 시작")
            self.status.setText(f"✅ 완료 (평균 오차 {c.calib_err:.0f}px)" if c.homography is not None
                                else "아직 안 함")


class PracticePage(StatusPage):
    def __init__(self, app):
        super().__init__(app, "4. 제스처 연습",
                         "연습 중에는 슬라이드 키를 실제로 보내지 않습니다. 메뉴에서 기능을 따로 켜고 끌 수 있습니다.")
        lay = QVBoxLayout(self)
        lay.addWidget(Preview(app, 520), 1)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.status)
        self.saw_laser = False
        self.saved = None

    def initializePage(self):
        st = self.app.settings
        self.saved = (st.laser, st.swipe, st.draw)
        st.laser = st.swipe = st.draw = True
        self.app.practice = True
        self.app.overlay.enabled = True
        self.app.apply_settings()
        self.start = (self.app.controller.swipe_count, len(self.app.overlay.undo_stack))
        self.saw_laser = False
        super().initializePage()

    def cleanupPage(self):
        self.restore()
        super().cleanupPage()

    def restore(self):
        if self.saved is None:
            return
        st = self.app.settings
        st.laser, st.swipe, st.draw = self.saved
        self.saved = None
        self.app.practice = False
        self.app.apply_settings()

    def update_status(self):
        app = self.app
        tip, tip_time, active, *_ = app.tracker.latest()
        if tip is not None and active and time.perf_counter() - tip_time < LOST_TIMEOUT:
            self.saw_laser = True
        swipes = app.controller.swipe_count - self.start[0]
        recent = app.overlay.undo_stack[self.start[1]:]
        strokes = sum(1 for kind, _ in recent if kind == "stroke")
        erased = any(kind == "clear" for kind, _ in recent)
        mark = lambda ok: "✅" if ok else "⬜"
        self.status.setText(
            f"{mark(self.saw_laser)} 검지 하나만 세우면 레이저가 켜집니다<br>"
            f"{mark(swipes > 0)} 손을 펴고(손가락을 붙여도 됨) 0.5초 안에 좌우로 쓸기 → 슬라이드 넘기기 ({swipes}회)<br>"
            f"{mark(strokes > 0)} 엄지를 옆으로 벌린 뒤(굵은 고리) 검지를 접어 엄지에 붙이고, 붙인 채로 움직여 그리기 ({strokes}획)<br>"
            f"{mark(erased)} 주먹을 0.6초 쥐면 판서를 모두 지웁니다")


class SetupWizard(QWizard):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setWindowTitle(f"{APP_NAME} 처음 설정")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.practice = PracticePage(app)
        for page in (PermissionPage(app), HandPage(app), CalibrationPage(app), self.practice):
            self.addPage(page)
        self.setButtonText(QWizard.WizardButton.FinishButton, "완료")
        self.setButtonText(QWizard.WizardButton.NextButton, "다음")
        self.setButtonText(QWizard.WizardButton.BackButton, "이전")
        self.setButtonText(QWizard.WizardButton.CancelButton, "나중에")
        self.finished.connect(self._done)
        self.resize(760, 620)

    def _done(self, result):
        for i in self.pageIds():
            self.page(i).timer.stop()
        self.practice.restore()
        if result == QWizard.DialogCode.Accepted:
            self.app.settings.onboarded = True
            self.app.settings.save()
            self.app.tray.showMessage(APP_NAME, f"{system.TRAY_NAME}의 레이저 아이콘에서 켜고 끌 수 있습니다.",
                                      QSystemTrayIcon.MessageIcon.Information, 4000)

    def restart(self):
        if not self.isVisible():
            super().restart()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)   # 설정 창을 닫아도 메뉴바/트레이에 남는다
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print(f"{system.TRAY_NAME}(시스템 트레이)를 쓸 수 없습니다. python -m apps.overlay 를 쓰세요.", flush=True)
        sys.exit(1)
    menubar = MenuBarApp(app)
    signal.signal(signal.SIGINT, lambda *_: menubar.quit())
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(200)
    code = app.exec()
    menubar.tracker.join(timeout=2)
    sys.exit(code)


if __name__ == "__main__":
    main()
