"""Read the fixed MISS counter as secondary evidence for rapid simultaneous notes."""

from bisect import bisect_right
from functools import lru_cache

import numpy as np

from .vision import MODEL

# At normalized 720p the score is centered. A digit's horizontal phase depends on
# the length of the number. Columns are relative to the counter crop at x = 841.
SLOTS = ((13,), (10, 16), (6, 13, 19), (3, 10, 16, 23))
COLUMNS = tuple(sorted({x for row in SLOTS for x in row}))


def normalize(image):
    f = image.reshape(-1, 54).astype("f")
    f -= f.mean(1, keepdims=True)
    return f / np.maximum(0.1, np.linalg.norm(f, axis=1, keepdims=True))


@lru_cache(maxsize=1)
def _banks():
    with np.load(MODEL / "digits.npz", allow_pickle=False) as weights:
        return weights["banks"]


def _read(d):
    bright = d.max(1) > 86

    def edges(i, j):
        return bright[:, i:j].any(1) | bright[:, 32 - j : 32 - i].any(1)

    n = np.select((edges(2, 6), edges(6, 9), edges(9, 12), bright[:, 12:20].any(1)), (4, 3, 2, 1), 0)
    banks = _banks()
    count = np.zeros((len(banks), len(n)), np.int32)
    confidence = np.zeros_like(count, dtype="f")
    for size, slots in enumerate(SLOTS, 1):
        ids = np.flatnonzero(n == size)
        for x in slots:
            cells = normalize(d[ids, 1:10, x : x + 6])
            glyphs = banks[:, COLUMNS.index(x)]
            logits = cells @ glyphs.transpose(0, 2, 1)
            count[:, ids] = 10 * count[:, ids] + logits.argmax(2)
            confidence[:, ids] += logits.max(2) / size
    # Select a single crop alignment for the recording.
    j = confidence.mean(1).argmax()
    return count[j], confidence[j]


def sequence(views):
    """Keep the longest monotone subsequence. A blend of two frames can look
    like a third valid number. Never interpret that as a burst of SLIDEs.
    """
    if views is None or views.digits is None:
        return None
    count, p = _read(views.digits)
    best = []
    index = []
    parent = np.full(len(count), -1)
    for i in np.flatnonzero(p > 0.74):
        z = int(count[i])
        j = bisect_right(best, z)
        if j:
            parent[i] = index[j - 1]
        if j == len(best):
            best.append(z)
            index.append(i)
        else:
            best[j] = z
            index[j] = i
    if len(index) < 0.74 * len(count) or best[-1] < 100:
        return None
    i = index[-1]
    valid = []
    while i != -1:
        valid.append(i)
        i = parent[i]
    keep = valid[::-1]
    return np.interp(views.times, views.times[keep], count[keep])


def layers(times, count, start, end):
    """Require a regular train of equal counter increments inside a sustain."""
    if count is None:
        return 0
    low, high = np.searchsorted(times, (start + .087, end - .023))
    beat = np.diff(count[low:high])
    index = np.flatnonzero(beat > .9)
    if len(index) < 4:
        return 0
    jumps = beat[index]
    voices = round(float(np.median(jumps)))
    if not 2 <= voices <= 24 or (abs(jumps - voices) < 0.05).mean() < .68:
        return 0
    gap = np.diff(times[low + index + 1])
    period = np.median(gap)
    if period < .06 or np.mean(abs(gap - period) < .052) < .68:
        return 0
    return voices
