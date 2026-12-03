import os
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication
import main
from ocr_engine import OCRWorker, read_panel
from test_solver import IsolatedDatabase
from vision import ChangeDetector, locate


SHOTS = Path(__file__).resolve().parents[1] / "screenshots"


def shot(stamp):
    path = next(SHOTS.glob("*" + stamp + ".png"), None)
    if path is None:
        raise unittest.SkipTest("Missing Krillion screenshot " + stamp)
    return cv2.imdecode(np.fromfile(path,dtype=np.uint8), cv2.IMREAD_COLOR)


class DetectorTests(unittest.TestCase):
    def test_dig_panel_with_stale_calibration(self):
        path = Path(__file__).with_name("dig_prompt.png")
        card = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        expected = "Name a Roman god or goddess."
        # A fallback selection can include the header, both lines and the footer.
        self.assertEqual(expected, read_panel(card, True)[0])
        stale_selection = (.09, .38, .38, .10)
        for scale, left, top in [(1., 253, 281), (.75, 340, 335)]:
            with self.subTest(scale=scale):
                frame = np.full((840, 1124, 3), 110, dtype=np.uint8)
                height, width = card.shape[:2]
                frame[top:top+height, left:left+width] = card
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                state, boxes = locate(frame, stale_selection)
                self.assertEqual("panel", state)
                (x, y, w, h), = boxes
                self.assertLessEqual(y + h, (top + 156) * scale)  # Above the footer.
                self.assertEqual(expected, read_panel(frame[y:y+h, x:x+w], True)[0])

    def test_real_frames_at_three_scales(self):
        for stamp, expected in [("225800","menu"),("225904","panel"),("230036","results")]:
            for scale in (.75,1.,1.5):
                with self.subTest(stage=expected,scale=scale):
                    frame = cv2.resize(shot(stamp),None,fx=scale,fy=scale)
                    state,boxes = locate(frame)
                    self.assertEqual(expected,state)
                    if state == "panel":
                        x,y,w,h=boxes[0]
                        self.assertLess(w*h,frame.shape[0]*frame.shape[1]*.08)
                        self.assertEqual("Name a horror movie.",read_panel(frame[y:y+h,x:x+w],True)[0])
                    else:
                        self.assertEqual([],boxes)

    def test_changed_text_and_transition(self):
        frame=shot("225904")
        _,boxes=locate(frame)
        x,y,w,h=boxes[0]
        detector=ChangeDetector()
        self.assertIsNone(detector.observe(frame, boxes)[1])
        _,item=detector.observe(frame,boxes)
        self.assertIsNotNone(item)
        detector.active=item
        self.assertEqual(("question",None),detector.observe(frame.copy(),boxes))
        changed=frame.copy()
        cv2.rectangle(changed,(x+64,y+8),(x+80,y+h-4),(0,0,0),-1)
        self.assertEqual(("transition",None),detector.observe(changed,boxes))
        self.assertIsNotNone(detector.observe(changed,boxes)[1])
        detector.observe(frame,[])
        self.assertIsNone(detector.observe(frame,boxes)[1])

    def test_wrapped_prompt_and_empty_round(self):
        frame=shot("225904")
        modified=frame.copy()
        modified[283:349,168:575]=frame[256:322,168:575]
        modified[254:316,185:559]=frame[253,185]
        for y,line in [(277,"Name a country whose name"),(304,"starts with the letter A.")]:
            cv2.putText(modified,line,(191,y),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv2.LINE_AA)
        state,boxes=locate(modified)
        self.assertEqual("panel",state)
        x,y,w,h=boxes[0]
        self.assertEqual("Name a country whose name starts with the letter A.",
                         read_panel(modified[y:y+h,x:x+w],True)[0])
        modified=frame.copy()
        modified[210:330,165:577]=frame[331,220]
        self.assertEqual(("transition",[]),locate(modified))

    def test_private_replay_monitor(self):
        frames = [shot("225800")]*2 + [shot("225904")]*5 + [shot("230036")]*3
        worker=OCRWorker()
        states,questions=[],[]
        worker.status.connect(states.append)
        worker.detected.connect(lambda text,ms: questions.append(text))
        class Replay:
            index=0
            def grab(self,region):
                frame=frames[self.index]
                x,y,w,h=[region[k] for k in ("left","top","width","height")]
                return frame[y:y+h,x:x+w]
        screen=Replay()
        def client():
            h,w=frames[screen.index].shape[:2]
            return (1,dict(left=0,top=0,width=w,height=h))
        def advance(ms):
            screen.index+=1
        with (patch("ocr_engine.game_client",side_effect=client),patch("ocr_engine.visible_box",return_value=True),
              patch("ocr_engine.load_region",return_value={}),patch.object(worker,"msleep",side_effect=advance),
              patch.object(worker,"isInterruptionRequested",side_effect=lambda: screen.index>=len(frames)),
              patch("ocr_engine.read_panel",wraps=read_panel) as ocr):
            worker.monitor(screen)
        self.assertEqual(["Name a horror movie."],questions)
        self.assertEqual(1,ocr.call_count)
        self.assertTrue({"menu","results","question"}.issubset(states))


class DesktopTests(IsolatedDatabase, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def until(self,predicate,timeout=8):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            self.app.processEvents(QEventLoop.AllEvents,20)
            if predicate():
                return
            time.sleep(.006)
        self.fail("Desktop condition timed out: " + self.window.status.text())

    def test_feedback_copy_expand_and_stale_reply(self):
        self.window=w=main.Window()
        w.fallback.setChecked(False)
        w.show()
        self.addCleanup(w.close)
        self.addCleanup(w.shutdown)
        self.until(lambda:w.ready)
        w.question.setText("Name a farm animal")
        w.solve_btn.click()
        self.until(lambda:w.current=="Name a farm animal")
        self.assertEqual("Alpaca",w.best.text())
        w.copy.click()
        self.assertEqual("Alpaca",self.app.clipboard().text())
        w.score.setCurrentIndex(w.score.findData(100))
        w.save.click()
        self.until(lambda:"100 pts" in w.source.text())
        with patch.object(main,"generate_answers",return_value=[dict(answer="Mule",source="AI",verified=0,score=None)]):
            w.rare.click()
            self.until(lambda:any(r["answer"]=="Mule" for r in w.rows))
        self.assertEqual("Alpaca",w.best.text())
        release=threading.Event()
        def delayed(*args):
            release.wait(2)
            return [dict(answer="Stale answer",source="AI",score=None,verified=0)]
        with patch.object(main,"generate_answers",side_effect=delayed):
            w.rare.click()
            w.question.setText("Name the capital city of any country")
            w.solve_btn.click()
            self.until(lambda:w.best.text()=="Ngerulmud")
            release.set()
            self.until(lambda:not w.active)
        self.assertNotIn("Stale answer",[r["answer"] for r in w.rows])
        self.assertIn("Archive",w.source.text())
