"""Compare 720p gameplay samples without giving credit for matching background.

The direct comparison uses camera pixels only. A second optional comparison
uses ablation masks captured by the Windows player for two different UGC
files at exactly the same presentation timestamps.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _inside():
    y, x = np.ogrid[:720, :1280]
    lane = (x - 639.86) / (3.8707 + 0.067503 * y) + 8
    # The same fixed camera calibration and crop apply on both sides. Stay
    # clear of the judgment glow and discard the static outer lane guides.
    return (lane > 0.06) & (lane < 15.94) & (y < 650) & (y > 126)


def _visible():
    y, x = np.ogrid[:720, :1280]
    return (y >= 121) & (y <= 653) & (x > 30) & (x < 1250) & ~((x < 396) & (y < 339))


FIELD = _inside()
VISIBLE = _visible()
FAMILIES = ("foreground", "cyan", "green", "pink")
LAYERS = ("slide", "air", "trace")


def direct(image):
    b, g, r = [plane.astype("i2") for plane in cv2.split(image)]
    peak = np.maximum(np.maximum(b, g), r)
    floor = np.minimum(np.minimum(b, g), r)
    # These are color bands, not ground truth labels. In particular, the pink
    # band includes some SLIDE textures as well as airborne action bars.
    masks = (
        (peak >= 55) & ((peak - floor >= 18) | (floor >= 130)),
        (b - r > 20) & (b > 55) & (g >= 35) & (b + 15 >= g),
        (g - b > 23) & (g - r > 27) & (g > 53),
        (np.minimum(b, r) - g > 43) & (r > 155) & (b > 140),
    )
    data = np.uint8(np.stack(masks, axis=-1))
    data[~FIELD] = 0
    return cv2.morphologyEx(data, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def ablation(image):
    return (image[:, :, ::-1] > 32) & VISIBLE[:, :, None]


def counts(target, output):
    """Foreground Dice, plus precision/recall within six screen pixels."""
    actual = int(target.sum())
    predicted = int(output.sum())
    intersect = int((target & output).sum())
    if not actual or not predicted:
        return [actual, predicted, 0, 0, 0]
    union = target | output
    x = np.flatnonzero(union.any(0))
    y = np.flatnonzero(union.any(1))
    area = np.s_[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
    a, b = target[area], output[area]
    dist_a = cv2.distanceTransform(np.uint8(~a), cv2.DIST_L2, 5)
    dist_b = cv2.distanceTransform(np.uint8(~b), cv2.DIST_L2, 5)
    return [
        actual,
        predicted,
        intersect,
        int(np.count_nonzero(dist_a[b] <= 6)),
        int(np.count_nonzero(dist_b[a] <= 6)),
    ]


def summarize(rows):
    summaries = {}
    for key in rows[0]["counts"]:
        a, b, i, correct, covered = map(int, np.sum([row["counts"][key] for row in rows], axis=0))
        p = correct / b if b else 0.0
        r = covered / a if a else 0.0
        summaries[key] = {
            "reference": a,
            "output": b,
            "intersection": i,
            "within_output": correct,
            "within_reference": covered,
            "dice": 2 * i / (a + b) if a + b else None,
            "precision6": p if b else None,
            "recall6": r if a else None,
            "f1_6": (2 * p * r / (p + r) if p + r else 0.0) if a + b else None,
        }
    return summaries


def image_at(directory, index, mask=False):
    filename = directory / (f"{index:05d}" + (".mask" if mask else "") + ".png")
    frame = cv2.imread(str(filename), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (720, 1280, 3):
        raise ValueError(f"Missing or incorrectly sized sample {filename}")
    return frame


def measure(video, player, reference=None, workers=3):
    schedule = json.loads((video / "frames.json").read_text("utf8"))
    if not schedule:
        raise ValueError("Empty sampling schedule")
    for directory in (player, reference):
        if directory is None:
            continue
        props = json.loads((directory / "capture.json").read_text("utf8"))
        if (
            props["frames"] != len(schedule)
            or props["lastFrame"] <= props["firstFrame"]
            or props["api"] != "Direct3D11"
            or props.get("judgmentHz") != 60
            or not props.get("songEffectClock")
            or props["width"] != 1280
            or props["height"] != 720
        ):
            raise ValueError(f"Invalid player capture in {directory}")
        # One global lead per file. No matching of individual frames or notes.
        shift = np.array([r[0] for r in schedule]) - props["seconds"]
        if np.ptp(shift) > 1e-5:
            raise ValueError("The chart and video timelines differ by a non-constant offset")

    def frame(i):
        t, category = schedule[i]
        left = direct(image_at(video, i))
        right = direct(image_at(player, i))
        data = {name: counts(left[:, :, j], right[:, :, j]) for j, name in enumerate(FAMILIES)}
        if reference is not None:
            a = ablation(image_at(reference, i, True))
            b = ablation(image_at(player, i, True))
            data.update({name: counts(a[:, :, j], b[:, :, j]) for j, name in enumerate(LAYERS)})
        return {"frame": i, "time": t, "selection": category, "counts": data}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(frame, range(len(schedule))))
    return {"summary": summarize(rows), "frames": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_frames", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = measure(args.video_frames, args.capture, args.reference)
    args.out.write_text(json.dumps(result, indent=2), "utf8")
    print(json.dumps(result["summary"], indent=2))
