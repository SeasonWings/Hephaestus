"""Continuous-time geometry checks on quantized UGC and an independent local C2S.

Score a ribbon once, including its time extent, even at a crossing. An unmatched
or duplicate path contributes its full area to the denominator. No per-path
time shift, clipping to the playfield or padding of the predicted ribbon.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from hephaestus.rhythm import Timing
from tools.evaluate import PARENTS, measure
from tools.labels import air_reference, reference


def _outside_anchor(tracks, time, lane, width, tag, parent):
    """Count the actual supporting cap, separately from tracks that later leave the field."""
    if lane < 0 or lane + width > 16:
        tracks["air_outside_anchor"].append(((lane, width, tag), (time,)))
        tracks["air_outside_parent"].append(((lane, width, tag, parent), (time,)))


def expected(chart, offset):
    tracks = defaultdict(list)
    for n in reference(chart):
        if not n.kind.endswith("slide") or not n.joints:
            continue
        points = [(n.time + offset, n.lane, n.width, 1.0)]
        points.extend((t + offset, x, w, 1.0) for t, x, w, _ in n.joints)
        tracks["slide"].append(np.asarray(points))
    for n in air_reference(chart):
        _outside_anchor(tracks, n.time + offset, n.lane, n.width, n.kind, n.parent)
        if n.kind not in ("H", "S") or not n.joints:
            continue
        points = [(n.time + offset, n.lane, n.width, n.start_height)]
        points.extend((t + offset, x, w, z) for (t, x, w, _), z in zip(n.joints, n.heights, strict=True))
        tracks["airslide" if n.kind == "S" else "airhold"].append(np.asarray(points))
        if n.kind == "H":
            _hold(tracks, points, n.parent, [q[3] for q in n.joints])
    return tracks


def _hold(tracks, points, parent, judged):
    t, x, w, _ = points[0]
    tracks["attachment"].append(((x, w, parent), (t,)))
    tracks["release"].append(((x, w, judged[-1]), (t, points[-1][0])))
    tracks["chain"].append(((x, w, parent, *judged), tuple(q[0] for q in points)))
    for point, hit in zip(points[1:], judged, strict=True):
        if hit:
            tracks["actions"].append(((x, w), (t, point[0])))


def exported(report):
    clock = Timing(**report["timing"])
    tracks = defaultdict(list)

    def knot(p, h=0):
        return clock.time(p["tick"]), p["lane"], p["width"], 1 + h / 20

    for event in report["events"]:
        if event["kind"].endswith("slide") and event["children"]:
            nodes = [knot(event), *(knot(p) for p in event["children"])]
            tracks["slide"].append(np.asarray(nodes))
        if not event.get("air"):
            continue
        head = event["children"][-1] if event["children"] else event
        _outside_anchor(
            tracks,
            clock.time(head["tick"]),
            head["lane"],
            head["width"],
            event["air"],
            PARENTS[event["kind"]],
        )
        if event.get("air_path"):
            points = [knot(head, event["air_height"])]
            points.extend(knot(p, p["height"]) for p in event["air_path"])
            hold = event["air"] == "H"
            tracks["airhold" if hold else "airslide"].append(np.asarray(points))
            if hold:
                judged = [not p["control"] for p in event["air_path"]]
                _hold(tracks, points, PARENTS[event["kind"]], judged)
    return tracks


def outside(points):
    return bool(np.any(points[:, 1] < 0) or np.any(points[:, 1] + points[:, 2] > 16))


def _area(p):
    return float(np.trapezoid(p[:, 2], p[:, 0]))


def _positive(dt, x):
    """Integral of max(x, 0), including a zero crossing within a segment."""
    a, b = x[:-1], x[1:]
    high = np.maximum(a, b).clip(min=0)
    low = np.minimum(a, b)
    width = high + low.clip(min=0)
    cut = (low < 0) & (high > 0)
    width[cut] = high[cut] ** 2 / (high[cut] - low[cut])
    return (width * dt).sum() * 0.5


def intersection(a, b):
    """Exact integral of the common width and absolute errors of the two linear paths."""
    left, right = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
    if right <= left:
        return np.zeros(6)
    t = np.union1d(a[:, 0], b[:, 0])
    t = t[(t >= left) & (t <= right)]
    dt = np.diff(t)
    x, w, h, y, v, z = (np.interp(t, p[:, 0], p[:, i]) for p in (a, b) for i in (1, 2, 3))
    l, r = x - y, (x + w) - (y + v)
    area = _positive(dt, l + w) + _positive(dt, l - v) - _positive(dt, l) - _positive(dt, r)

    def error(d):
        return _positive(dt, d) + _positive(dt, -d)

    # Height is reported independently. One unit is one displayed level.
    return np.array([max(0, area), right - left, error((l + r) / 2), error(l), error(r), error(h - z)])


def pair(a, b):
    """A single one-to-one assignment for the entire lifespan of each path."""
    cost = np.zeros((len(a), len(b)))
    comparisons = {}
    starts = np.array([p[0, 0] for p in b])
    stops = np.array([p[-1, 0] for p in b])
    for i, p in enumerate(a):
        for j in np.flatnonzero((starts < p[-1, 0]) & (stops > p[0, 0])):
            row = intersection(p, b[j])
            if row[0] > 1e-9:
                comparisons[i, j] = row
                cost[i, j] = row[0]
    chosen = zip(*linear_sum_assignment(-cost))
    return {(i, j): comparisons[i, j] for i, j in chosen if (i, j) in comparisons}


def geometry(a, b):
    scores = pair(a, b)
    areas = np.array([_area(p) for p in a])
    predictions = np.array([_area(p) for p in b])
    matched = sum(scores.values(), np.zeros(6))
    return {
        "reference": len(a),
        "predicted": len(b),
        "paired": len(scores),
        "area": float(areas.sum()),
        "predicted_area": float(predictions.sum()),
        "overlap": float(matched[0]),
        "seconds": float(matched[1]),
        "center_error": float(matched[2]),
        "left_error": float(matched[3]),
        "right_error": float(matched[4]),
        "height_error": float(matched[5]),
        "over95": sum(1 for (i, j), v in scores.items() if 2 * v[0] >= 0.95 * (areas[i] + predictions[j])),
        "over99": sum(1 for (i, j), v in scores.items() if 2 * v[0] >= 0.99 * (areas[i] + predictions[j])),
    }


def endpoint_events(paths):
    # Keep short simultaneous jumps visible in a second score. They have
    # almost no area in the continuous-time comparison above.
    return [(tuple(p[[0, -1], 1:3].ravel()), tuple(p[[0, -1], 0])) for p in paths]


def evaluate(a, b):
    data = {}
    for key in ("slide", "airslide", "airhold"):
        data[key] = geometry(a[key], b[key])
        if key != "airhold":
            data[key + "_outside"] = geometry(
                [p for p in a[key] if outside(p)], [p for p in b[key] if outside(p)]
            )
    for name in ("slide", "airslide"):
        for suffix in ("", "_outside"):
            expected_rows = endpoint_events(p for p in a[name] if not suffix or outside(p))
            predicted_rows = endpoint_events(p for p in b[name] if not suffix or outside(p))
            stats = measure(expected_rows, predicted_rows)
            data[name + suffix + "_endpoints"] = {k: stats[k] for k in ("matched", "expected", "predicted")}
    for key in ("air_outside_anchor", "air_outside_parent"):
        stats = measure(a[key], b[key])
        data[key] = {k: stats[k] for k in ("matched", "expected", "predicted")}
    for key in ("attachment", "release", "actions", "chain"):
        stats = measure(a[key], b[key])
        data["airhold_" + key] = {k: stats[k] for k in ("matched", "expected", "predicted")}
    return data


def summarize(cases):
    result = {}
    for metric, fields in cases[0].items():
        r = {k: sum(v[metric][k] for v in cases) for k in fields}
        if "area" in r:
            total = r["area"] + r["predicted_area"]
            r["dice"] = 2 * r["overlap"] / total if total else None
            for name in ("center", "left", "right", "height"):
                r[name + "_mae"] = r[name + "_error"] / r["seconds"] if r["seconds"] else None
        else:
            total = r["expected"] + r["predicted"]
            r["f1"] = 2 * r["matched"] / total if total else None
        result[metric] = r
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--chart", type=Path, required=True)
    ap.add_argument("--offset", type=float, required=True)
    args = ap.parse_args()
    if not math.isfinite(args.offset):
        ap.error("Offset must be finite")
    report = json.loads(args.analysis.read_text("utf8"))
    result = evaluate(expected(args.chart, args.offset), exported(report))
    print(json.dumps(summarize([result]), indent=2))


if __name__ == "__main__":
    main()
