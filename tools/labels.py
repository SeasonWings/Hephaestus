"""Offline alignment / scoring only. The video transcriber never reads reference charts."""

import bisect
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import correlate

from hephaestus.projection import COL, HZ
from tools.prepare import CACHE, EXTRA_FOLDERS, ROOT

ARROWS = {"AIR": "UC", "AUL": "UL", "AUR": "UR", "ADW": "DC", "ADL": "DL", "ADR": "DR"}


@dataclass
class Label:
    time: float
    lane: int
    width: int
    kind: str
    air: str = ""
    tick: int = 0
    end: float = 0.0
    end_lane: int = 0
    end_width: int = 0
    # Child geometry is kept separately from the original marker benchmark.
    joints: list[tuple[float, int, int, bool]] = field(default_factory=list)
    no_line: bool = False


def _timeline(path):
    rows = [s.split() for s in path.read_text("utf-8-sig").splitlines() if s.strip()]
    resolution = int(next(x[1] for x in rows if x[0] == "RESOLUTION"))

    def tick(r):
        return int(r[1]) * resolution + int(r[2])

    bpms = sorted([(tick(x), float(x[3])) for x in rows if x[0] == "BPM"], key=lambda x: x[0])
    base, secs, period = [], [], []
    for t, bpm in bpms:
        sec = secs[-1] + (t - base[-1]) * period[-1] if base else 0.0
        base.append(t)
        secs.append(sec)
        period.append(240 / resolution / bpm)

    def to_time(t):
        i = bisect.bisect_right(base, t) - 1
        return secs[i] + (t - base[i]) * period[i]

    return rows, tick, to_time


def reference(path):
    rows, tick, to_time = _timeline(path)
    notes = []
    attached = {}
    paths = defaultdict(list)

    def add(t, x, w, kind):
        item = Label(to_time(t), x, w, kind, tick=t)
        notes.append(item)
        return item

    for r in rows:
        k = r[0]
        if (
            k
            not in (
                "TAP",
                "CHR",
                "FLK",
                "MNE",
                "HLD",
                "HXD",
                "SLD",
                "SLC",
                "SXD",
                "SXC",
                "AHD",
                "AHX",
                "ASD",
                "ASC",
            )
            and k not in ARROWS
        ):
            continue
        t, x, w = tick(r), int(r[3]), int(r[4])
        if k in ("TAP", "CHR", "FLK", "MNE"):
            add(t, x, w, {"TAP": "tap", "CHR": "ex", "FLK": "flick", "MNE": "damage"}[k])
        elif k in ("HLD", "HXD"):
            end = t + int(r[5])
            head = add(t, x, w, "hold" if k == "HLD" else "exhold")
            head.end, head.end_lane, head.end_width = to_time(end), x, w
            add(end, x, w, "h_end")
        elif k in ("SLD", "SLC", "SXD", "SXC"):
            key = (t, x, w, len(r) > 8 and r[8] == "NCL")
            if paths[key]:
                head, step = paths[key].pop(0)
                if step is not None:
                    step.kind = "s_step"
            else:
                head = add(t, x, w, "exslide" if k.startswith("SX") else "slide")
                head.no_line = key[3]
            end, ex, ew = t + int(r[5]), int(r[6]), int(r[7])
            head.end, head.end_lane, head.end_width = to_time(end), ex, ew
            head.joints.append((head.end, ex, ew, k[-1] == "D"))
            step = add(end, ex, ew, "s_end") if k[-1] == "D" else None
            paths[(end, ex, ew, key[3])].append((head, step))
        elif k in ARROWS:
            attached[t, x, w] = ARROWS[k]
        elif r[5] not in ("AHD", "ASD", "ASC"):
            attached[t, x, w] = "H" if k.startswith("AH") else "S"
    for item in notes:
        item.air = attached.get((item.tick, item.lane, item.width), "")
    return sorted(notes, key=lambda n: n.time)


@dataclass
class AirLabel:
    kind: str
    time: float
    lane: int
    width: int
    parent: str
    joints: list[tuple[float, int, int, bool]] = field(default_factory=list)
    start_height: float = 5.0
    heights: list[float] = field(default_factory=list)


def air_reference(path):
    """Read each AIR once, including non-judged ASC/AHX ends and motion between actions."""
    rows, tick, to_time = _timeline(path)
    result = []
    ending = defaultdict(list)
    for r in rows:
        kind = r[0]
        if kind not in ARROWS and kind not in ("ASD", "ASC", "AHD", "AHX"):
            continue
        t, x, w = tick(r), int(r[3]), int(r[4])
        tag = r[5]
        if kind in ARROWS:
            result.append(AirLabel(ARROWS[kind], to_time(t), x, w, tag))
            continue
        slide = kind.startswith("AS")
        family = "S" if slide else "H"
        continuing = tag in (("ASD", "ASC") if slide else ("AHD", "AHX"))
        if continuing:
            key = (family, t, x, w, float(r[6]) if slide else 0, tag == "ASD")
            if not ending[key]:
                continue
            index = min(ending[key])
            ending[key].remove(index)
        else:
            index = len(result)
            result.append(
                AirLabel(family, to_time(t), x, w, tag, start_height=float(r[6]) if slide else 5.0)
            )
        end = t + int(r[7] if slide else r[6])
        ex, ew = (int(r[8]), int(r[9])) if slide else (x, w)
        judge = kind.endswith("D")
        result[index].joints.append((to_time(end), ex, ew, judge))
        result[index].heights.append(float(r[10]) if slide else 5.0)
        key = (family, end, ex, ew, float(r[10]) if slide else 0, slide and judge)
        ending[key].append(index)
    return result


def align(flat, notes):
    """Search a constant video lead using chromatic key edges, not the song title."""
    rows = len(flat)
    # Sample two narrow, inset columns per lane; full-width glare is less informative.
    a = (flat[:, 6::COL].min(2).astype("f") + flat[:, 10::COL].min(2)) * 0.5
    edge = np.zeros_like(a)
    edge[2:-2] = np.maximum(0, a[4:] - a[:-4])
    labels = np.zeros_like(a)
    for n in notes:
        if n.kind == "damage" or not 0 <= n.lane < 16 or n.time * HZ >= rows - 1:
            continue
        labels[round(n.time * HZ), n.lane : min(16, n.lane + n.width)] = 1
    scores = sum(correlate(e, x, mode="full", method="fft") for e, x in zip(edge.T, labels.T))
    start = rows - 1
    k = np.argmax(scores[start - HZ * 4 : start + HZ * 24]) + start - HZ * 4
    frac = scores[k - 1] - 2 * scores[k] + scores[k + 1]
    d = 0.5 * (scores[k - 1] - scores[k + 1]) / frac if frac else 0.0
    return float((k - start + d) / HZ), float(scores[k] / max(1, labels.sum()))


def chart_index():
    manifest = json.loads(next((ROOT / "outputs").glob("*/Hephaestus-MATE-pairs.json")).read_text("utf8"))
    groups = [
        manifest,
        *(json.loads((ROOT / "tools" / (name + ".json")).read_text("utf8")) for name in EXTRA_FOLDERS),
    ]
    return {c["ref"]: c for group in groups for c in group["charts"]}


def recording_path(flat):
    record = json.loads(Path(flat.filename).with_suffix(".json").read_text("utf8"))["recording"]
    folder = record["split"] if record["split"] in EXTRA_FOLDERS else "videos"
    return ROOT / "data" / folder / record["file"]


def camera_views(flat):
    from hephaestus.airview import Views
    from hephaestus.projection import Field

    base = Path(flat.filename)
    field = Field(**json.loads(base.with_suffix(".json").read_text("utf8"))["field"])
    path = base.with_suffix(".views.npz")
    if not path.is_file():
        raise FileNotFoundError(f"Run tools.prepare with --depth for this recording first: {base.stem}")
    return Views.load(path, field)


def upper_strip(flat):
    high = np.load(Path(flat.filename).with_suffix(".air.npy"), mmap_mode="r")
    if high.shape != flat.shape or high.dtype != flat.dtype:
        raise ValueError("Mismatched ground and AIR projections")
    return high


def datasets(option, subset="train_candidate", refs=None):
    by_ref = chart_index()
    for file in sorted(CACHE.glob("*.json")):
        meta = json.loads(file.read_text("utf8"))
        key = meta["recording"]["ref"]
        ch = by_ref[key]
        if (subset is not None and ch["split"] != subset) or (refs is not None and key not in refs):
            continue
        target = option / ch["c2s"]
        if hashlib.sha256(target.read_bytes()).hexdigest() != ch["sha256"]:
            raise ValueError(f"Wrong revision of {ch['chartId']}")
        flat = np.load(file.with_suffix(".npy"), mmap_mode="r")
        notes = reference(target)
        offset, score = align(flat, notes)
        yield key, flat, notes, offset, score, meta["field"]["seconds"]


if __name__ == "__main__":
    import sys
    from collections import Counter

    for key, flat, notes, off, score, scale in datasets(Path(sys.argv[1])):
        print(
            key,
            f"offset {off:.5f} contrast {score:.1f} K {scale:.4f}",
            len(notes),
            Counter(n.kind for n in notes),
            flush=True,
        )
