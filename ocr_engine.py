import ctypes
import ctypes.wintypes
import json
import logging
import threading
import time
from pathlib import Path

import mss
import numpy as np
from PySide6.QtCore import Qt, QRect, QThread, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QCursor
from PySide6.QtWidgets import QWidget, QApplication
from rapidocr import RapidOCR

from game_window import game_client, relative_box, visible_box
from vision import ChangeDetector, fingerprint, locate, recognized_text, same_image

CONFIG = Path(__file__).parent / "ocr_config.json"
log = logging.getLogger(__name__)
_engine = None
_lock = threading.Lock()


def save_region(region):
    config = dict(region)
    client = game_client(require_foreground=False)
    if client:
        ratio = relative_box(region, client[1])
        if ratio:
            config["relative"] = ratio
    temp = CONFIG.with_suffix(".tmp")
    temp.write_text(json.dumps(config, indent=4), encoding="utf-8")
    temp.replace(CONFIG)


def load_region():
    try:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        if all(isinstance(data[k], int) for k in ("left","top","width","height")) and min(data["width"],data["height"]) > 0:
            rel = data.get("relative")
            if rel is not None and not (isinstance(rel, list) and len(rel)==4 and
                    all(isinstance(v,(int,float)) and 0 <= v <= 1 for v in rel) and
                    rel[2] > 0 and rel[3] > 0 and rel[0]+rel[2] <= 1.000001 and rel[1]+rel[3] <= 1.000001):
                data.pop("relative", None)
            return data
    except (KeyError, TypeError, OSError, ValueError):
        pass
    return {}


def physical_cursor():
    point = ctypes.wintypes.POINT()
    ctypes.windll.user32.GetPhysicalCursorPos(ctypes.byref(point))
    return point.x, point.y


class RegionSelector(QWidget):

    selected = Signal(dict)
    cancelled = Signal()

    def __init__(self):
        super().__init__()

        self.start = None
        self.end = None
        self.physical_start = None

        self.setWindowFlags(
            Qt.FramelessWindowHint |
            Qt.WindowStaysOnTopHint |
            Qt.Tool
        )

        self.setAttribute(
            Qt.WA_TranslucentBackground
        )

        self.setCursor(Qt.CrossCursor)

        screen = QApplication.screenAt(
            QCursor.pos()
        )

        if screen is None:
            screen = QApplication.primaryScreen()

        self.setGeometry(screen.geometry())

    def paintEvent(self, event):
        painter = QPainter(self)

        painter.fillRect(
            self.rect(),
            QColor(0, 0, 0, 110)
        )

        if self.start and self.end:
            rect = QRect(
                self.start, self.end
            ).normalized()

            painter.setCompositionMode(
                QPainter.CompositionMode_Clear
            )
            painter.fillRect(rect, Qt.transparent)

            painter.setCompositionMode(
                QPainter.CompositionMode_SourceOver
            )

            painter.setPen(
                QPen(QColor("#818cf8"), 3)
            )
            painter.drawRect(rect)

        painter.setPen(QColor("white"))

        painter.drawText(
            30, 40,
            "Select question area | ESC to cancel"
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start = event.position().toPoint()
            self.end = self.start
            self.physical_start = physical_cursor()
            self.update()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.physical_start is None:
            return

        x1, y1 = self.physical_start
        x2, y2 = physical_cursor()

        region = {
            "left": min(x1, x2),
            "top": min(y1, y2),
            "width": abs(x2 - x1),
            "height": abs(y2 - y1)
        }

        self.close()

        if region["width"] < 20 or region["height"] < 15:
            self.cancelled.emit()
            return

        self.selected.emit(region)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
            self.cancelled.emit()


def read_panel(image, automatic):
    global _engine
    start = time.perf_counter()
    with _lock:
        if _engine is None:
            _engine = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "warning",
                                       "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                                       "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                                       "Det.limit_type": "max", "Det.limit_side_len": 736})
        text = recognized_text(_engine(image), automatic)
    elapsed = (time.perf_counter()-start)*1000
    log.info("ocr elapsed_ms=%.0f crop=%dx%d detected=%s", elapsed, image.shape[1], image.shape[0], bool(text))
    return text, elapsed


def grab(screen, region):
    return np.asarray(screen.grab(region))[:, :, :3].copy()


class OCRWorker(QThread):
    detected = Signal(str, float)
    status = Signal(str)
    timing = Signal(float)

    def __init__(self, region=None):
        super().__init__()
        self.region = region

    def run(self):
        try:
            with mss.mss() as screen:
                if self.region is not None:
                    text, elapsed = read_panel(grab(screen, self.region), False)
                    self.timing.emit(elapsed)
                    if text and not self.isInterruptionRequested():
                        self.detected.emit(text, elapsed)
                    else:
                        self.status.emit("No text in the selection.")
                else:
                    self.monitor(screen)
        except Exception as error:
            log.exception("capture failed")
            self.status.emit(f"Capture error: {error}")

    def monitor(self, screen):
        config = load_region()
        detector = ChangeDetector()
        previous_status = None
        last_client = None
        sampled_frames, capture_ms, detection_ms = 0, 0., 0.
        while not self.isInterruptionRequested():
            client = game_client()
            state = "Waiting for a visible Roblox window"
            if client != last_client:
                detector = ChangeDetector()
                last_client = client
            if client:
                hwnd, region = client
                start = time.perf_counter()
                frame = grab(screen, region)
                captured = time.perf_counter()
                calibration = config.get("relative") or (relative_box(config, region) if config else None)
                layout, candidates = locate(frame, calibration)
                boxes = [box for box in candidates if visible_box(hwnd, region, box)]
                state, item = detector.observe(frame, boxes)
                capture_ms += (captured-start)*1000
                detection_ms += (time.perf_counter()-captured)*1000
                sampled_frames += 1
                if sampled_frames == 20:
                    log.info("vision frames=20 capture_avg_ms=%.1f detection_avg_ms=%.1f",
                             capture_ms/sampled_frames, detection_ms/sampled_frames)
                    sampled_frames, capture_ms, detection_ms = 0, 0., 0.
                if not candidates and layout != "unrecognized layout":
                    state = layout
                if item:
                    box, signature = item
                    x,y,w,h = box
                    text, elapsed = read_panel(frame[y:y+h,x:x+w], True)
                    self.timing.emit(elapsed)
                    if text and not self.isInterruptionRequested() and client == game_client() and visible_box(hwnd, region, box):
                        actual = dict(left=region["left"]+x, top=region["top"]+y, width=w, height=h)
                        if same_image(signature, fingerprint(grab(screen, actual))):
                            detector.active = item
                            self.detected.emit(text, elapsed)
                            state = "question"
            if state != previous_status:
                self.status.emit(state)
                previous_status = state
            self.msleep(240)
