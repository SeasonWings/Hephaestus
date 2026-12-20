"""Recompute 0 to 6 pixel foreground scores from an existing full capture."""

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from hephaestus.project import fingerprint

from .compare import frames
from .measure import direct, image_at


def _covered(a, b):
    distance = cv2.distanceTransform(np.uint8(~b), cv2.DIST_L2, 5)
    bins = np.ceil(distance[a].clip(max=7)).astype("i4")
    return np.cumsum(np.bincount(bins, minlength=8))[:7]


def _compare(images, i, image):
    a = direct(image)[:, :, 0]
    b = direct(image_at(images, i))[:, :, 0]
    if not a.any() or not b.any():
        return np.zeros((2, 7), np.int64)
    union = a | b
    y = np.flatnonzero(union.any(1))
    x = np.flatnonzero(union.any(0))
    area = np.s_[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
    a, b = a[area], b[area]
    return np.stack([_covered(a, b), _covered(b, a)])


def curve(path, video):
    data = json.loads((path / "comparison.json").read_text("utf8"))
    if fingerprint(video) != data["video_sha256"]:
        raise ValueError("Video does not match the measured recording.")
    log = data["frames"]
    hits = np.zeros((2, 7), np.int64)
    count = 0
    with ThreadPoolExecutor(3) as pool:
        tasks = deque()
        for i, (t, image) in enumerate(frames(video, data["stride"], data["source_origin"], pixels=True)):
            if i >= len(log) or abs(t - log[i]["time"]) > 1e-5:
                raise ValueError("Video presentation times differ from the capture.")
            tasks.append(pool.submit(_compare, path / "frames", i, image))
            count += 1
            if len(tasks) >= 6:
                hits += tasks.popleft().result()
        for task in tasks:
            hits += task.result()
    metrics = data["summary"]["foreground"]
    if count != len(log) or not (
        hits[0, 0] == hits[1, 0] == metrics["intersection"]
        and hits[0, 6] == metrics["within_reference"]
        and hits[1, 6] == metrics["within_output"]
    ):
        raise ValueError("Capture changed after the original comparison.")
    if not metrics["output"] or not metrics["reference"]:
        raise ValueError("The comparison needs visible foreground on both sides.")
    r = hits[0] / metrics["reference"]
    p = hits[1] / metrics["output"]
    f1 = np.divide(2 * r * p, r + p, out=np.zeros_like(r), where=r + p > 0)
    return [{"radius_px": i, "precision": p[i], "recall": r[i], "f1": f1[i]} for i in range(7)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("video", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(curve(args.capture, args.video), indent=2))
