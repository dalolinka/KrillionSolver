"""Small CPU-only operations on a captured Roblox client. Boxes are client-relative pixels."""
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=32)
def _template(name, scale):
    path = Path(__file__).parent / "models" / "panel" / (name + ".png")
    original = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)


def _anchor(gray, name, bounds, threshold):
    x0,y0,x1,y1 = bounds
    crop = gray[y0:y1,x0:x1]
    best = None
    for scale in (1., .85, 1.18, .7, 1.4):
        tpl = _template(name, scale)
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            continue
        _, value, _, (x,y) = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
        if value >= threshold and (best is None or value > best[0]):
            best = (value,x+x0,y+y0,scale)
            if value >= .93:
                break
    return best


def locate(frame, calibrated=None):
    h,w = frame.shape[:2]
    ratio = 792/w
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=ratio, fy=ratio), cv2.COLOR_BGR2GRAY)
    sh,sw = gray.shape
    middle = (int(sw*.04), int(sh*.15), int(sw*.93), int(sh*.83))
    # Both skins begin the footer with the same arrow and "rarer answers".
    # The rest of the caption changes from "sink deeper" to "dig deeper".
    footer = _anchor(gray, "footer", middle, .72)
    if footer:
        _,x,y,s = footer
        header = _anchor(gray, "header", (max(0,x-int(12*s)),max(0,y-int(195*s)),
                                           min(sw,x+int(72*s)),y), .62)
        if header:
            _,hx,hy,hs = header
            left, top = max(0,min(x,hx)-int(3*s)), hy+int(18*hs)
            # Find the panel's right edge on the blank scanline above the footer.
            line = gray[max(top,y-2),left:]
            level = float(np.median(line[:max(5,int(15*s))]))
            outside = (np.abs(line.astype(float)-level) > 16).astype(np.uint8)
            edge = np.flatnonzero(np.convolve(outside,np.ones(8),mode="valid") >= 8)
            edge = edge[edge > int(235*s)]
            right = left + (int(edge[0]) if edge.size else min(len(line), int(550*s)))
            box = (int(left/ratio),int(top/ratio),int((right-left)/ratio),int((y-top)/ratio))
            if box[2] >= 50 and box[3] >= 10:
                return "panel", [box]
    if _anchor(gray, "menu", (0, int(sh*.30), int(sw*.86), int(sh*.85)), .75):
        return "menu", []
    result_area = (int(sw*.12), int(sh*.65), int(sw*.87), sh)
    if any(_anchor(gray, name, result_area, .78) for name in ("results", "dig_results")):
        return "results", []
    if footer or _anchor(gray, "hud", (int(sw*.22),0,int(sw*.75),int(sh*.4)), .72):
        if calibrated:
            x,y,rw,rh = calibrated
            return "calibrated", [(int(x*w),int(y*h),int(rw*w),int(rh*h))]
        return "transition", []
    return "unrecognized layout", panels(frame, calibrated)


def fingerprint(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 32), interpolation=cv2.INTER_AREA)


def same_image(a, b):
    if a is None or b is None:
        return False
    diff = cv2.absdiff(a, b)
    return np.count_nonzero(diff > 26) < 5 and diff.mean() < 3


def panels(frame, calibrated=None):
    h, w = frame.shape[:2]
    boxes = []
    if calibrated:
        x, y, rw, rh = calibrated
        box = int(x*w), int(y*h), int(rw*w), int(rh*h)
        if box[2] >= 40 and box[3] >= 14:
            boxes.append(box)
    scale = min(1., 760/w)
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape
    edges = cv2.Canny(gray, 60, 145)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (.20*sw < bw < .97*sw and .032*sh < bh < .35*sh and 2.4 < bw/bh < 24):
            continue
        if cv2.contourArea(contour) < bw*bh*.74:
            continue
        inset = max(3, int(bh*.08))
        ink = edges[y+inset:y+bh-inset, x+inset:x+bw-inset]
        if not ink.size or not .008 < np.count_nonzero(ink)/ink.size < .40:
            continue
        score = 2 + bw/sw - abs((x+bw/2)/sw-.5) - .3*abs((y+bh/2)/sh-.42)
        proposals.append((score, (x+inset,y+inset,bw-2*inset,bh-2*inset)))

    # Also detect text drawn directly on the game scene, including wrapped prompts.
    grouped = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, sw//50), 3)))
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if .18*sw < bw < .94*sw and 7 <= bh < .15*sh and bw/bh > 3:
            pad = max(6, bh//2)
            x0,y0 = max(0, x-pad),max(0, y-pad)
            box = (x0,y0,min(sw,x+bw+pad)-x0,min(sh,y+bh+pad)-y0)
            proposals.append((1+bw/sw-abs((x+bw/2)/sw-.5), box))
    for _, (x,y,bw,bh) in sorted(proposals, reverse=True):
        box = (int(x/scale),int(y/scale),min(w-int(x/scale),int(bw/scale)),min(h-int(y/scale),int(bh/scale)))
        if any(overlap(box, other) > .68 for other in boxes):
            continue
        boxes.append(box)
        if len(boxes) >= 4:
            break
    return boxes


def overlap(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    area = max(0,min(x+w,xx+ww)-max(x,xx))*max(0,min(y+h,yy+hh)-max(y,yy))
    return area / max(1, w*h+ww*hh-area)


class ChangeDetector:
    def __init__(self):
        self.previous = []
        self.read = []
        self.active = None

    def observe(self, frame, boxes):
        current = []
        for box in boxes:
            x,y,w,h = box
            crop = frame[y:y+h, x:x+w]
            if crop.size and crop.std() >= 6:
                current.append((box, fingerprint(crop)))
        def seen(item, collection):
            return any(overlap(item[0], other[0]) > .83 and same_image(item[1], other[1]) for other in collection)
        self.read = [old for old in self.read if seen(old, current)]
        stable = [item for item in current if seen(item, self.previous)]
        self.previous = current
        if self.active is not None and seen(self.active, current):
            return "question", None
        self.active = None
        for item in stable:
            if not seen(item, self.read):
                self.read.append(item)
                return "scan", item
        if not current:
            return "waiting for panel", None
        return ("menu / results" if len(stable) == len(current) else "transition"), None


QUESTION_START = re.compile(r"\b(?:name|list|identify|give (?:me |an? )?|something|which|what|who|where|how many)\b", re.I)
RESULT_TEXT = re.compile(r"\b(?:correct answer|your answer|top answers|round results|you scored|leaderboard|time.s up|was rejected|deep cut|next round)\b", re.I)
PROMPT_FOOTER = re.compile(r"^[\W_]*rarer\s+answers\s+(?:sink|dig)\s+deeper\b", re.I)


def recognized_text(output, automatic):
    if not output.txts:
        return ""
    groups = []
    for box, text, score in zip(output.boxes, output.txts, output.scores):
        if score < .55:
            continue
        x,y = box.min(axis=0)
        height = max(1, box[:,1].max()-y)
        groups.append((float(y+height/2), float(x), float(height), text.strip()))
    lines = []
    for center, x, height, text in sorted(groups):
        if not lines or center-lines[-1][0] > .55*max(height,lines[-1][1]):
            lines.append((center,height,[]))
        lines[-1][2].append((x,text))
    strings = [" ".join(word for _,word in sorted(words)) for _,_,words in lines]
    if not automatic:
        return " ".join(strings).strip()
    if RESULT_TEXT.search(" ".join(strings)):
        return ""
    for i, line in enumerate(strings):
        start = QUESTION_START.search(line)
        if start and start.start() <= 12:
            question_lines = [line[start.start():]]
            for continuation in strings[i+1:]:
                if PROMPT_FOOTER.match(continuation):
                    break
                question_lines.append(continuation)
            text = " ".join(question_lines)
            if len(text.split()) >= 3 and len(text) <= 500:
                return text
    return ""
