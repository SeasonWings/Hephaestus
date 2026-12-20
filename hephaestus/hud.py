import re
import unicodedata
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

from .media import read_frame

DIFFICULTY = {"BASIC": 0, "ADVANCED": 1, "EXPERT": 2, "MASTER": 3, "WORLD'S END": 4, "ULTIMA": 5}


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.use_det": False,
            "Global.use_cls": False,
            "Global.use_vertical_padding": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def recognize(crop, invert=False):
    enlarged = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    r = ocr_engine()(255 - enlarged if invert else enlarged)
    text = "".join(r.txts or ()).strip()
    return text, float(np.mean(r.scores)) if text else 0.0


def _best(options):
    if not options:
        return ""
    votes = Counter()
    for text, score in options:
        if text:
            votes[text] += score
    return votes.most_common(1)[0][0] if votes else ""


def scrolling_title(samples):
    """Stitch a moving caption until its first characters repeat after the gap."""
    if len(samples) < 3:
        return None
    previous = samples[0]
    canvas = previous.copy()
    width = previous.shape[1]
    offset = 0
    for image in samples[1:]:
        # Compare overlapping text, away from clipped left and right glyphs.
        r = cv2.matchTemplate(previous, image[:, 5:-37], cv2.TM_CCOEFF_NORMED).ravel()
        dx = int(np.argmax(r)) - 5
        if r.max() < 0.85 or dx < 0:
            return None
        previous = image
        if not dx:
            continue
        offset += dx
        seam = width // 2
        canvas = np.hstack((canvas[:, : offset + seam], image[:, seam:]))
        if offset < 90:
            continue
        start = width - 8
        match = cv2.matchTemplate(canvas[:, start:], canvas[:, 4:86], cv2.TM_CCOEFF_NORMED).ravel()
        if match.max() < 0.87:
            continue
        end = start + int(match.argmax()) - 4
        if canvas[:, end - 15 : end].mean() < 220:
            continue
        crop = canvas[:, :end]
        cols = np.flatnonzero(crop.min(axis=(0, 2)) < 100)
        if len(cols) and cols[-1] >= width - 7:
            return recognize(crop[:, : cols[-1] + 5])
    return None


def metadata(path, source):
    frames = [read_frame(path, p * source.duration) for p in (0.09, 0.27, 0.48, 0.73, 0.92)]
    hdr = np.median([im[:117, 900:1235] for im in frames], axis=0).astype(np.uint8)
    if np.mean(hdr[80:96, 100:322] > 180) < 0.45:
        raise ValueError("曲名栏未定位。请使用同布局的完整内录。")
    titles = [recognize(im[78:97, 998:1231]) for im in frames]
    artists = [recognize(im[99:115, 998:1231]) for im in frames]
    diff = recognize(hdr[43:75, 96:267])[0].upper()
    if "WORLD" in diff:
        diff = "WORLD'S END"
    if diff not in DIFFICULTY:
        diff = _best([recognize(im[44:74, 996:1150]) for im in frames])
    levels = [recognize(im[43:78, 1175:1229]) for im in frames]
    level = unicodedata.normalize("NFKC", _best(levels)).replace(" ", "")
    attr = ""
    if diff == "WORLD'S END":
        attr = level[:1]
        slots = [
            cv2.cvtColor(hdr[30:40, x : x + 8], cv2.COLOR_BGR2GRAY).std() > 22
            for x in (277, 286, 295, 304, 313)
        ]
        level = str(sum(slots)) if any(slots) and slots == sorted(slots, reverse=True) else ""
    elif not re.fullmatch(r"\d{1,2}\+?", level):
        level = ""
    speed_text = unicodedata.normalize("NFKC", recognize(hdr[3:23, 31:137])[0])
    speed = re.search(r"\d{1,2}[.,]\d{1,2}", speed_text)
    mirror = recognize(hdr[3:23, 202:316])[0].upper()
    artist = _best(artists)
    return {
        "title": _best(titles),
        "artist": artist,
        "difficulty": diff if diff in DIFFICULTY else "",
        "level": level,
        "we_attribute": attr,
        "chart_constant": None,
        "speed": float(speed[0].replace(",", ".")) if speed else None,
        "mirror": "OFF" if "OFF" in mirror else "ON" if "ON" in mirror else "?",
        "title_samples": [s for s, _ in titles],
        "title_score": round(np.mean([s for _, s in titles]), 3),
    }


def counters(samples):
    # Only read the fixed HUD. Floating MISS bubbles do not give reliable counts.
    valid = [im for im in samples if im[:, 402:496].mean() > 6]
    if not valid:
        return {}
    scores = {}
    for name, lo, hi in (("miss", 455, 492), ("jc", 135, 172), ("attack", 353, 389)):
        values = []
        for im in valid[-5:]:
            crop = im[4:22, lo:hi]
            if np.max(crop) < 70:
                continue
            text, sc = recognize(crop, invert=True)
            if text.isdecimal() and sc > 0.65:
                values.append((text, sc))
        if values:
            scores[name] = int(_best(values))
    return scores
