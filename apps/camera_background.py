"""화면에 보이는 카메라 영상과 포인터가 같은 표시 영역을 사용한다."""
import os
import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QRadialGradient
from PySide6.QtWidgets import QWidget


def camera_viewport(geometry, frame_size):
    """전체 프레임을 비율 유지해 배치한 전역 논리 사각형. crop/늘림이 없다."""
    gx, gy, width, height = geometry
    fw, fh = frame_size
    scale = min(width / fw, height / fh)
    vw, vh = max(2, round(fw * scale)), max(2, round(fh * scale))
    return (gx + (width - vw) // 2, gy + (height - vh) // 2, vw, vh)


class CameraBackground(QWidget):
    def __init__(self, screen):
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("카메라 보기 — 창 모드")
        if sys.platform == "win32" and "Malgun Gothic" not in QFontDatabase.families():
            # offscreen 환경에서도 Windows의 기존 글꼴을 읽어 한글 HUD를 표시한다.
            font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
            if font.is_file():
                QFontDatabase.addApplicationFont(str(font))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if hasattr(screen, "geometryChanged"):
            self.setScreen(screen)
        r = screen.geometry()
        w, h = min(960, round(r.width() * 0.62)), min(600, round(r.height() * 0.62))
        self.setGeometry(r.x() + 16, r.y() + 40, w, h)
        self.frame = self.image = self.frame_size = None
        self.hud = "카메라 준비 중… (q: 종료)"
        self.key_handler = self.close_handler = None
        self.pointer, self.pointer_visible = None, False

    def set_pointer(self, position, visible):
        self.pointer, self.pointer_visible = position, visible
        self.update()

    def set_hud(self, text):
        if text != self.hud:
            self.hud = text
            self.update()

    def keyPressEvent(self, event):
        if self.key_handler is not None:
            self.key_handler(event)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        handler, self.close_handler = self.close_handler, None
        if handler is not None:
            handler()
        event.accept()

    def set_frame(self, frame, frame_size=None):
        if frame is self.frame:
            return
        self.frame = frame  # QImage가 참조하는 NumPy 버퍼의 수명을 유지한다.
        if frame is None:
            self.image = self.frame_size = None
        else:
            h, w = frame.shape[:2]
            self.frame_size = frame_size or (w, h)
            self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_RGB888)
        self.update()

    def video_geometry(self, frame_size=None):
        origin = self.mapToGlobal(QPoint(0, 0))
        return camera_viewport((origin.x(), origin.y(), self.width(), self.height()),
                               frame_size or self.frame_size or (16, 9))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.image is not None:
            x, y, w, h = self.video_geometry()
            origin = self.mapToGlobal(QPoint(0, 0))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(QRect(x - origin.x(), y - origin.y(), w, h), self.image)
        if self.isWindow():
            painter.fillRect(QRect(0, 0, self.width(), 48), QColor(0, 0, 0, 140))
            painter.setPen(Qt.GlobalColor.white)
            painter.setFont(QFont("Malgun Gothic", 10))
            painter.drawText(QRect(10, 4, self.width() - 20, 42),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                             self.hud)
        if self.pointer_visible and self.pointer is not None:
            origin = self.mapToGlobal(QPoint(0, 0))
            point = QPointF(self.pointer[0] - origin.x(), self.pointer[1] - origin.y())
            glow = QRadialGradient(point, 34)
            glow.setColorAt(0, QColor(255, 30, 10, 240))
            glow.setColorAt(0.3, QColor(255, 0, 0, 150))
            glow.setColorAt(1, QColor(255, 0, 0, 0))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(point, 34, 34)
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawEllipse(point, 2, 2)
        painter.end()
