"""Recover isolated SLIDE bodies when the start or end cap is obscured."""

from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d, median_filter

from . import counter
from .edges import Marker
from .paths import _center
from .ribbon import _controls


def _gaps(response, notes):
    times = (np.arange(len(response)) + 0.375) / 150
    covered = np.zeros(len(response), bool)
    for p in notes:
        if p.kind.endswith("slide"):
            a, b = np.searchsorted(times, [p.head.time - 0.02, p.points[-1].time + 0.02])
            covered[a:b] = True
    # Join short holes caused by occlusion, but never extend the recovered
    # area across another SLIDE that has already been accounted for.
    support = (response[:, :, 1] > 122).sum(1)
    active = binary_closing(support > 9, np.ones(13)) & ~covered
    for i, j in np.flatnonzero(np.diff(np.r_[False, active, False].astype("i1"))).reshape(-1, 2):
        if i < 375 or j - i < 60 or np.mean(support[i:j] > 9) < 0.76 or np.median(support[i:j]) < 14:
            continue
        if np.mean(response[i:j, :, 0].max(1) > 135) >= 0.36:
            yield i, j


def _rowset(array):
    mat = array[:, :, 1].astype("f") > 112
    rr = array[:, :, 0]
    loc = (rr >= cv2.dilate(rr, np.ones((1, 7), np.uint8))) & (rr >= 85) & (rr > np.roll(rr, 1, axis=1))
    diff = np.diff(np.pad(mat.astype("i1"), ((0, 0), (1, 1))), axis=1)
    out = []
    for i, row in enumerate(diff):
        spans = []
        for a, b in zip(np.flatnonzero(row > 0), np.flatnonzero(row < 0)):
            if b - a < 5:
                continue
            peaks = np.flatnonzero(loc[i, a:b]) + a + 0.5
            if len(peaks) > 1:
                peaks = peaks[np.r_[True, np.diff(peaks) > 7]]
            if len(peaks) > 1 and np.ptp(peaks) > 0.28 * (b - a):
                borders = np.r_[a, (peaks[1:] + peaks[:-1]) * 0.5, b]
                for q, u, p in zip(borders, borders[1:], peaks):
                    x0 = 0.67 * (u + q) * 0.5 + 0.33 * p
                    spans.append((x0 / 8, (u - q) / 8))
            else:
                at = (b + a) * 0.5
                if len(peaks) == 1 and abs(peaks[0] - at) < 4:
                    at = at * 0.6 + peaks[0] * 0.4
                spans.append((at / 8, (b - a) / 8))
        out.append(spans)
    return out


def _resolve(array):
    spans = _rowset(array)
    counts = np.array(list(map(len, spans)))
    count = max(1, min(4, int(np.percentile(median_filter(counts, size=11), 66))))
    xw = np.full((count, len(array), 2), np.nan)
    for i, s in enumerate(spans):
        if not len(s):
            continue
        if len(s) == count:
            xw[:, i] = s
        elif len(s) > count:
            while len(s) > count:
                gap = [z[0] - a[0] - 0.45 * (z[1] + a[1]) for a, z in pairwise(s)]
                j = np.argmin(gap)
                if gap[j] > 1.1:
                    s.pop(int(np.argmin([n[1] for n in s])))
                    continue
                l = s[j][0] - 0.5 * s[j][1]
                r = s[j + 1][0] + 0.5 * s[j + 1][1]
                s[j : j + 2] = [((r + l) / 2, r - l)]
            xw[:, i] = s
        else:
            # Keep both incoming strands attached through a temporary merger.
            if len(s) == 1 and count == 2:
                middle, width = s[0]
                if width > 6:
                    xw[:, i] = [
                        (middle - width * 0.25, width * 0.5),
                        (middle + width * 0.25, width * 0.5),
                    ]
                else:
                    xw[:, i] = s * count
            elif len(s) == count - 1:
                j = np.argmax([z[1] for z in s])
                xw[:, i] = s[:j] + s[j : j + 1] + s[j:]
            elif len(s) == 1:
                xw[:, i] = s * count
    for a in xw:
        for values in a.T:
            v = np.isfinite(values)
            if v.sum() < 3:
                return []
            values[:] = np.interp(np.arange(len(values)), np.flatnonzero(v), values[v])
            values[:] = gaussian_filter1d(median_filter(values, 5), 1.14)
    return xw


def _edge(markers, used, time, middle, width, start):
    kinds = ("slide", "exslide") if start else ("s_end",)
    matches = []
    for i, m in enumerate(markers):
        if m.kind not in kinds or i in used or m.stream or abs(m.time - time) >= 0.24:
            continue
        distance = abs(_center(m) - middle)
        if distance < max(2.4, width * 0.55):
            cost = abs(m.time - time) * 8 + distance + 0.3 * abs(m.width - width)
            matches.append((cost, i, m))
    if matches:
        cost, i, m = min(matches)
        if cost < 3.9:
            return m
    size = round(max(1, min(16, width)))
    lane = round(max(0, min(16 - size, middle - size / 2)))
    return Marker(float(time), lane, size, "slide" if start else "s_end", 0.64)


def recover(markers, notes, views, response):
    """Commit only measured caps and real step observations as editable markers."""
    gaps = list(_gaps(response, notes))
    if not gaps:
        return
    hits = counter.sequence(views)
    if hits is None:
        return
    # A head left over as a short key may still be the true long head.
    protected = {id(point) for p in notes if p.kind.endswith("slide") for point in (p.head, *p.points)}
    used = {i for i, m in enumerate(markers) if id(m) in protected}
    stream = max((m.stream for m in markers), default=0)
    inserted = []
    existing = set(map(id, markers))
    for i, j in gaps:
        start, end = (np.array([i, j]) + 0.375) / 150
        before, after = np.interp([start, end], views.times, hits)
        if after - before < 2.5:
            continue
        times = (np.arange(i, j) + 0.375) / 150
        for lane, width in (row.T for row in _resolve(response[i:j])):
            head = _edge(markers, used, start, np.median(lane[:6]), np.median(width[:6]), True)
            tail = _edge(markers, used, end, np.median(lane[-6:]), np.median(width[-6:]), False)
            if tail.time <= head.time + 0.16:
                continue
            # Reuse existing observations; a new bend is never a new judged step.
            chain = [head]
            for idx, m in enumerate(markers):
                if (
                    m.kind != "s_step"
                    or idx in used
                    or m.stream
                    or not chain[-1].time + 0.015 < m.time < tail.time - 0.015
                ):
                    continue
                if (
                    abs(np.interp(m.time, times, lane) - _center(m)) < 0.77
                    and abs(np.interp(m.time, times, width) - m.width) < 1.55
                ):
                    chain.append(m)
                    used.add(idx)
            chain.append(tail)
            controls = []
            for a, b in pairwise(chain):
                part = (times > a.time + 0.014) & (times < b.time - 0.014)
                if part.sum() <= 3:
                    continue
                t = np.r_[a.time, times[part], b.time]
                x = np.r_[_center(a), lane[part], _center(b)]
                w = np.r_[a.width, width[part], b.width]
                controls.extend((m.time - head.time, m.lane, m.width) for m in _controls(t, x, w, False))
            head.recovered_controls = tuple(controls)
            stream += 1
            for m in chain:
                m.stream = stream
                if id(m) not in existing:
                    inserted.append(m)
    if inserted:
        markers.extend(inserted)
        markers.sort(key=lambda m: (m.time, m.lane))
