"""Score competing SLIDE edges using both endpoints and the full projected stroke."""

from functools import lru_cache

import numpy as np

from .vision import MODEL


def _features(tr, rb):
    a, b = tr.source, tr.end
    x, y = a.lane + 0.5 * a.width, b.lane + 0.5 * b.width
    w, r = a.width, b.width
    ct = tr.centers
    n = len(ct)
    pre, post = min(n, 6), min(n, 3)
    d = b.time - a.time
    start = (b.time * 600 - tr.rows[-1]) / 6
    obs = tr.support
    vec = np.diff(np.r_[x, ct, y])
    gaps = np.diff(np.r_[-1, np.flatnonzero(obs > 0.46), n]) - 1
    l0 = abs(ct[0] - x)
    l1 = abs(ct[-1] - y)
    smooth = abs(np.diff(vec))
    # Duration-normalized distance alone can hide a jump on the last sample.
    # Timestamps of projected center samples and the corresponding unit-speed line.
    u = np.clip((tr.rows / 600 - a.time) / d, 0, 1)
    linear = x + (y - x) * u
    err = np.abs(ct - linear)
    wid = w + u * (r - w)
    fs = [
        a.confidence,
        b.confidence,
        a.branch_confidence,
        float(a.kind == "s_step"),
        float(b.kind == "s_step"),
        float(a.kind == "exslide"),
        float(bool(b.air)),
        np.log1p(d * 10),
        np.clip(d, 0, 2),
        abs(y - x),
        y - x if x < 8 else x - y,
        w,
        r,
        abs(w - r),
        float(w == r),
        float(x == y),
        min(x, 16 - x),
        min(y, 16 - y),
        abs(y - x) / (0.10 + d),
        min(4, (w + r) / (1 + d * 20)),
        tr.cost,
        float(tr.hidden),
        obs.mean(),
        np.mean(obs > 0.45),
        obs[:pre].mean(),
        obs[-pre:].mean(),
        gaps.max() / n,
        min(12, gaps.max()),
        l0,
        l1,
        l0 / max(1, w),
        l1 / max(1, r),
        abs(np.mean(ct[:post]) - x),
        abs(np.mean(ct[-post:]) - y),
        abs(vec).max(),
        abs(vec).mean(),
        smooth.max(),
        smooth.mean(),
        np.sum(abs(vec)) / (1 + abs(y - x)),
        np.ptp(ct),
        err.mean(),
        err.max(),
        abs(2 * ct[0] - ct[min(1, n - 1)] - x),
        abs(ct[-1] + (ct[-1] - ct[max(n - 2, 0)]) * start - y),
    ]
    vals = rb[np.minimum(len(rb) - 1, (tr.rows / 4).astype(int))]
    rows = np.arange(n)
    ids = np.rint(np.column_stack([ct, linear]) * 8 - 0.5).astype(int).clip(0, 127)
    mat = vals[rows[:, None], ids].astype("f")
    for col in (0, 1):
        p0 = mat[:, col, 0] / 255
        body = mat[:, col, 1] / 255
        ww = mat[:, col, 2] / 15
        we = abs(wid - ww)
        fs.extend(
            [
                p0.mean(),
                body.mean(),
                np.mean(p0 > 0.5),
                np.mean(body > 0.72),
                np.median(we),
                float(np.median(ww)),
                np.median(we[:pre]),
                np.median(we[-pre:]),
                p0[:pre].mean(),
                p0[-pre:].mean(),
                body[:pre].mean(),
                body[-pre:].mean(),
            ]
        )
    return fs


def _rank_features(arr, i, j, h, t):
    out = []
    for ix, n in [(i, h), (j, t)]:
        cnt = np.bincount(ix, minlength=n)
        out.append(np.log1p(cnt[ix]))
        for col in (19, 20, 28, 29, 40, 44, 45, 56):
            vals = arr[:, col] * (-1 if col in (44, 45, 56) else 1)
            best = np.full(n, np.inf)
            np.minimum.at(best, ix, vals)
            out.append(np.minimum(8, vals - best[ix]))
    return np.column_stack((arr, *out))


def observations(traces, heads, ends, field):
    starts = {id(m): k for k, m in enumerate(heads)}
    stops = {id(m): k for k, m in enumerate(ends)}
    pairs = np.array([(starts[id(t.source)], stops[id(t.end)]) for t in traces])
    features = np.array([_features(t, field) for t in traces], dtype="f")
    return pairs, _rank_features(features, *pairs.T, len(heads), len(ends))


@lru_cache(maxsize=1)
def _weights():
    with np.load(MODEL / "junctions.npz", allow_pickle=False) as file:
        return dict(file)


def scores(x):
    weights = _weights()
    result = np.zeros(len(x), dtype="f")
    for j in range(3):
        prefix = str(j) + "_"
        z = np.clip((x - weights[prefix + "mu"]) / weights[prefix + "std"], -5, 5)
        for i in (0, 3, 6):
            key = prefix + str(i)
            z = z @ weights[key + ".weight"].T + weights[key + ".bias"]
            if i != 6:
                np.maximum(z, 0, out=z)
        result += z[:, 0]
    return result / 3
