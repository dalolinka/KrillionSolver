import logging
import sys
import time
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import Qt, QThread, QTimer, Slot
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget,
)

import database as db
from ai_engine import generate_answers
from candidate_ranking import log_ranking, needs_ai, source_label
from ocr_engine import OCRWorker, RegionSelector, save_region
from solver import merge_answers, search, warm_search

log = logging.getLogger(__name__)


class Job(QThread):
    def __init__(self, lane, token, work):
        super().__init__()
        self.lane, self.token, self.work = lane, token, work
        self.value, self.error = None, ""
        self.elapsed = 0.

    def run(self):
        start = time.perf_counter()
        try:
            self.value = self.work()
        except Exception as exc:
            self.error = str(exc)
            log.warning("%s failed (%s)", self.lane, type(exc).__name__)
        finally:
            self.elapsed = (time.perf_counter()-start)*1000
            log.info("%s total_ms=%.1f", self.lane, self.elapsed)


def evidence(row):
    source = row["source"]
    if source == "Related":
        return f'Related · {row.get("origin", "")}'
    if source == "Roblox":
        text = f'Roblox · {row["score"]} pts'
        if row["count"] > 1:
            text += f' · {row["count"]} plays · avg {row["average"]:.0f}'
        return text
    if source == "Archive" and row["score"] is not None:
        return f'Archive · {row["score"]} pts'
    return source_label(row) + " · untested"


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.token = 0
        self.active = {}
        self.pending = {}
        self.rows, self.context = [], []
        self.banned = []
        self.current = ""
        self.auto_ai_token = None
        self.ready = self.closing = False
        self.capture = self.selector = None
        self.capture_stopping = False
        self.manual_pending = False
        self.times = dict(OCR=None, Local=None, AI=None)
        self.setWindowTitle("Krillion Solver")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self.resize(424, 642)
        self.setStyleSheet("""
            QWidget { background:#111827; color:#eef2ff; font:10pt 'Segoe UI'; }
            QPushButton, QComboBox, QLineEdit, QListWidget { background:#202c40; border:1px solid #41516a;
                border-radius:5px; padding:5px; }
            QPushButton:hover { background:#374862; }
            QPushButton:disabled { color:#8694a8; }
            QPushButton:checked, QPushButton#primary { background:#4338a0; }
            QListWidget::item { padding:4px; }
            QListWidget::item:selected { background:#4338a0; }
        """)
        layout = QVBoxLayout(self)
        def row(*widgets):
            line = QHBoxLayout()
            for widget in widgets:
                line.addWidget(widget)
            layout.addLayout(line)
        self.auto = QPushButton("Automatic Detection OFF", checkable=True)
        self.manual = QPushButton("Manual Scan")
        row(self.auto, self.manual)
        self.capture_status = QLabel("Detection idle")
        layout.addWidget(self.capture_status)
        layout.addWidget(QLabel("Question"))
        self.question = QLineEdit(placeholderText="Detected question or type a prompt")
        self.question.setMaxLength(500)
        self.solve_btn = QPushButton("Find answers")
        self.solve_btn.setObjectName("primary")
        row(self.question, self.solve_btn)
        self.fallback = QCheckBox("Automatic AI fallback")
        self.fallback.setChecked(True)
        layout.addWidget(self.fallback)
        self.timing = QLabel()
        self.timing.setStyleSheet("color:#b4c4dd;")
        layout.addWidget(self.timing)
        self.status = QLabel("Opening database and local search index…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(QLabel("Best answer"))
        self.best = QLabel("—")
        self.best.setWordWrap(True)
        self.best.setStyleSheet("font-size:22px; font-weight:600; color:#b8b7ff;")
        layout.addWidget(self.best)
        self.source = QLabel()
        self.source.setWordWrap(True)
        layout.addWidget(self.source)
        self.copy = QPushButton("Copy best")
        self.rare = QPushButton("Generate Rarer Answers")
        row(self.copy, self.rare)
        layout.addWidget(QLabel("Alternative answers"))
        self.alternatives = QListWidget()
        layout.addWidget(self.alternatives, 1)
        layout.addWidget(QLabel("Register game result"))
        self.answer = QLineEdit(placeholderText="Answer played")
        self.score = QComboBox()
        for name, value in zip(("Rejected","Plankton","Too Clever","Schooler","Rare","Deep Cut","One in a Krillion"), db.SCORES):
            self.score.addItem(f"{name} · {value}", value)
        self.save = QPushButton("Save result")
        row(self.answer, self.score, self.save)
        self.auto.toggled.connect(self.toggle_auto)
        self.manual.clicked.connect(self.manual_scan)
        self.question.textChanged.connect(self.invalidate)
        self.question.returnPressed.connect(self.solve)
        self.solve_btn.clicked.connect(self.solve)
        self.rare.clicked.connect(self.rarer)
        self.save.clicked.connect(self.register)
        self.copy.clicked.connect(self.copy_best)
        self.alternatives.itemClicked.connect(self.select_answer)
        self.fallback.toggled.connect(self.fallback_changed)
        self.update_times()
        self.buttons()
        self.submit("init", warm_search)

    def update_times(self):
        self.timing.setText("     ".join(f"{k}  {v:.0f} ms" if v is not None else f"{k}  —"
                                         for k,v in self.times.items()))

    def buttons(self):
        have = self.ready and bool(self.question.text().strip())
        self.solve_btn.setEnabled(have)
        self.copy.setEnabled(bool(self.rows))
        self.rare.setEnabled(have and self.current == self.question.text().strip()
                             and not self.active.keys() & {"ai", "local", "write"})
        self.save.setEnabled(have and "write" not in self.active)

    @Slot()
    def invalidate(self):
        self.token += 1
        self.pending.clear()
        self.current = ""
        self.rows, self.context, self.banned = [], [], []
        self.times = dict(OCR=None, Local=None, AI=None)
        self.update_times()
        self.render()
        if self.ready:
            self.status.setText("Ready to find answers.")

    def render(self, preserve=False):
        self.alternatives.clear()
        best = self.rows[0] if self.rows else None
        self.best.setText(best["answer"] if best else "—")
        self.source.setText(evidence(best) if best else "")
        self.source.setToolTip(best.get("rank_reason","") if best else "")
        if not preserve or not self.answer.text().strip():
            self.answer.setText(best["answer"] if best else "")
        for item in self.rows[1:]:
            entry = QListWidgetItem(f'{item["answer"]}  |  {evidence(item)}')
            entry.setData(Qt.UserRole, item["answer"])
            entry.setToolTip(item.get("rank_reason",""))
            self.alternatives.addItem(entry)
        self.buttons()

    def submit(self, lane, work):
        job_spec = self.token, work
        if lane in self.active:
            self.pending[lane] = job_spec
        else:
            self.launch(lane, job_spec)

    def launch(self, lane, spec):
        token, work = spec
        job = Job(lane, token, work)
        self.active[lane] = job
        job.finished.connect(self.finished_job)
        job.start()
        self.buttons()

    @Slot()
    def finished_job(self):
        job = self.sender()
        lane = job.lane
        del self.active[lane]
        current = job.token == self.token
        if not self.closing:
            if lane == "init":
                self.ready = not job.error
                self.status.setText(job.error or "Ready.")
                if self.ready and self.question.text().strip():
                    self.solve()
            elif lane == "write" and job.error:
                self.status.setText("Save error: " + job.error)
            elif current:
                if lane == "ai":
                    self.times["AI"] = job.elapsed
                if job.error:
                    self.status.setText(f"{lane.capitalize()} error: {job.error}")
                elif lane == "local":
                    self.rows, self.context, self.times["Local"], self.banned = job.value
                    self.current = self.question.text().strip()
                    self.render()
                    self.status.setText(f"{len(self.rows)} local or cached answers.")
                    if self.fallback.isChecked() and needs_ai(self.rows):
                        self.start_ai(automatic=True)
                elif lane == "ai":
                    old_best = self.rows[0]["answer"] if self.rows else ""
                    preserve = self.answer.hasFocus() or self.answer.text() != old_best
                    started = time.perf_counter()
                    self.rows = merge_answers(self.current, self.rows, job.value, rejected=self.banned)
                    log_ranking(self.current,self.rows,"combined_ranking",(time.perf_counter()-started)*1000)
                    self.render(preserve=preserve)
                    self.status.setText(f"{len(self.rows)} answers after AI.")
                elif lane == "write":
                    self.solve()
                    self.status.setText("Game result saved.")
                self.update_times()
            pending = self.pending.pop(lane, None)
            if pending and pending[0] == self.token:
                self.launch(lane, pending)
        job.deleteLater()
        self.buttons()
        if self.closing:
            self.finish_close()

    @Slot()
    def solve(self):
        q = self.question.text().strip()
        if not self.ready or not q:
            return
        if "local" in self.active and self.active["local"].token == self.token:
            return
        self.token += 1
        self.pending.clear()
        self.status.setText("Searching local answers…")
        def local():
            rows, ctx, ms = search(q)
            return rows, ctx, ms, db.get_rejected_answers(q)
        self.submit("local", local)

    def start_ai(self, automatic=False):
        q = self.current
        if not q:
            return
        excluded = [r["answer"] for r in self.rows]
        ctx = list(self.context)
        self.auto_ai_token = self.token if automatic else None
        self.status.setText("Finding additional answers with Groq…")
        incumbents = list(self.rows[:6])
        self.submit("ai", lambda: generate_answers(q, excluded, ctx, incumbents, not automatic))

    @Slot()
    def rarer(self):
        self.start_ai()

    @Slot(bool)
    def fallback_changed(self, enabled):
        if not enabled and "ai" in self.active and self.auto_ai_token == self.token:
            self.token += 1
            self.pending.pop("ai", None)
            self.status.setText("Automatic AI fallback off.")

    def copy_best(self):
        if self.rows:
            QApplication.clipboard().setText(self.rows[0]["answer"])
            self.answer.setText(self.rows[0]["answer"])
            self.status.setText("Best answer copied.")

    def select_answer(self, entry):
        name = entry.data(Qt.UserRole)
        self.answer.setText(name)
        QApplication.clipboard().setText(name)
        self.status.setText("Selected answer copied.")

    @Slot()
    def register(self):
        q, a = self.question.text().strip(), self.answer.text().strip()
        score = self.score.currentData()
        if not q or not a:
            self.status.setText("Enter the question and the answer played.")
            return
        self.token += 1
        self.pending.clear()
        self.submit("write", lambda: db.save_score(q,a,score))

    @Slot(bool)
    def toggle_auto(self, enabled):
        self.auto.setText("Automatic Detection " + ("ON" if enabled else "OFF"))
        if self.capture:
            self.capture_stopping = True
            self.capture.requestInterruption()
        elif enabled and not self.manual_pending:
            self.start_capture(None)
        if not enabled:
            self.capture_status.setText("Detection idle")

    def start_capture(self, region):
        if self.closing:
            return
        worker = OCRWorker(region)
        self.capture = worker
        self.capture_stopping = False
        worker.detected.connect(self.detected)
        worker.status.connect(self.capture_message)
        worker.timing.connect(self.ocr_time)
        worker.finished.connect(self.capture_finished)
        worker.start()

    @Slot(str)
    def capture_message(self, message):
        if self.sender() is self.capture and not self.capture_stopping:
            self.capture_status.setText("Detection · " + message)

    @Slot(float)
    def ocr_time(self, ms):
        if self.sender() is self.capture and not self.capture_stopping:
            self.times["OCR"] = ms
            self.update_times()

    @Slot(str, float)
    def detected(self, text, ms):
        if self.closing or self.sender() is not self.capture or self.capture_stopping:
            return
        if text != self.question.text() or not self.current:
            self.question.setText(text)
            self.solve()
        self.times["OCR"] = ms
        self.update_times()

    @Slot()
    def capture_finished(self):
        worker = self.sender()
        self.capture = None
        worker.deleteLater()
        if self.closing:
            self.finish_close()
        elif self.manual_pending:
            self.choose_region()
        elif worker.region is not None:
            self.manual.setEnabled(True)
            self.show()
            if self.auto.isChecked():
                self.start_capture(None)
        elif self.auto.isChecked():
            if self.capture_stopping:
                self.start_capture(None)
            else:
                message = self.capture_status.text()
                self.auto.setChecked(False)
                self.capture_status.setText(message)

    def manual_scan(self):
        self.manual_pending = True
        self.manual.setEnabled(False)
        if self.capture:
            self.capture_stopping = True
            self.capture.requestInterruption()
        else:
            self.choose_region()

    def choose_region(self):
        self.hide()
        self.selector = RegionSelector()
        self.selector.selected.connect(self.region_selected)
        self.selector.cancelled.connect(self.cancel_selection)
        self.selector.show()
        self.selector.activateWindow()

    @Slot(dict)
    def region_selected(self, region):
        self.manual_pending = False
        try:
            save_region(region)
        except OSError as exc:
            self.capture_status.setText(f"Calibration save error: {exc}")
        QTimer.singleShot(180, lambda: self.start_capture(region))

    @Slot()
    def cancel_selection(self):
        self.manual_pending = False
        self.manual.setEnabled(True)
        self.show()
        if self.auto.isChecked():
            self.start_capture(None)

    def closeEvent(self, event):
        self.closing = True
        self.pending.clear()
        if self.capture:
            self.capture.requestInterruption()
        if self.active or self.capture:
            event.ignore()
            self.setEnabled(False)
            self.status.setText("Finishing the current operation…")
        else:
            event.accept()

    def finish_close(self):
        if not self.active and self.capture is None:
            QTimer.singleShot(0, self.close)

    @Slot()
    def shutdown(self):
        self.closing = True
        self.pending.clear()
        if self.capture:
            self.capture.requestInterruption()
            self.capture.wait()
        for job in self.active.values():
            job.wait()


def main():
    handler = RotatingFileHandler(db.ROOT / "solver.log", maxBytes=500_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    app = QApplication(sys.argv)
    # Selecting a manual region temporarily hides the main window.
    app.setQuitOnLastWindowClosed(False)
    window = Window()
    app.aboutToQuit.connect(window.shutdown)
    app.lastWindowClosed.connect(lambda: app.quit() if window.closing else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
