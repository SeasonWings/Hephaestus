"""Reproduce the trace and ribbon estimators from local video / chart pairs.

Run as python -m tools.train_geometry. Training never runs in the desktop app.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from hephaestus import decoration as dec
from hephaestus import media, projection
from hephaestus.project import fingerprint
from tools.labels import _timeline, reference

MANIFEST = json.loads(Path(__file__).with_name("geometry_samples.json").read_text("utf8"))


class Clip:
    def __init__(self, key, data, options, cache, need_sides):
        self.key = key
        item = MANIFEST["clips"][key]
        self.offset = item["offset"]
        video = data / item["source"]
        self.chart = options / item["chart"]
        if fingerprint(video) != item["video_sha256"] or fingerprint(self.chart) != item["chart_sha256"]:
            raise ValueError(f"{key}: local pair differs from the training manifest")
        directory = cache / key
        directory.mkdir(exist_ok=True, parents=True)
        self.ground = directory / "ground.npy"
        self.side = directory / "side.npy"
        if not self.ground.is_file() or (need_sides and not self.side.is_file()):
            src = media.probe(video)
            field = projection.calibrate(video, src, item["speed"])
            # Training retained extra context at the end for side crops.
            sides = dec.SidePlanes(field, item["duration"] + 0.46) if need_sides else None
            strip, _, _ = projection.scan(video, src, field, sides=sides)
            np.save(self.ground, dec.ground_plane(strip))
            if sides is not None:
                np.save(self.side, sides.finish())
            print(f"Prepared {key}", flush=True)

    def lines(self, side, n):
        height = dec.ROWS if side else projection.WIDTH
        mask = np.zeros((height * (2 if side else 1), n), np.uint8)
        rows, tick, seconds = _timeline(self.chart)
        for r in rows:
            if r[0] != "ALD" or int(r[5]):
                continue
            r = r + ["DEF", "DEF"]
            if r[11] == "NON":
                continue
            x, y = int(r[3]) + int(r[4]) / 2, int(r[8]) + int(r[9]) / 2
            z, h = float(r[6]), float(r[10])
            at = tick(r)
            a = round((seconds(at) + self.offset) * dec.RATE)
            b = round((seconds(at + int(r[7])) + self.offset) * dec.RATE)
            lateral = x == y and x in (0.5, 15.5)
            if side and lateral and r[12] == "DEF":
                start = height if x > 8 else 0
                p = round(dec.TOP - dec.LEVEL_SCALE * (z - 1))
                q = round(dec.TOP - dec.LEVEL_SCALE * (h - 1))
                cv2.line(mask[start : start + height], (a, p), (b, q), 255)
            elif not side and z == h == 1 and not lateral:
                cv2.line(
                    mask, (a, round(projection.COL * x - 0.5)), (b, round(projection.COL * y - 0.5)), 255
                )
        return mask


class TraceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hi = conv(5, 8, (5, 3))
        self.lo = nn.Sequential(nn.MaxPool2d(2), conv(8, 12), conv(12, 12))
        self.far = nn.Sequential(nn.MaxPool2d(2), conv(12, 16), conv(16, 16), conv(16, 16))
        self.mid = conv(28, 12)
        self.end = nn.Sequential(conv(20, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        x = self.hi(x)
        z = self.lo(x)
        q = self.far(z)
        z = self.mid(
            torch.cat(
                (z, fn.interpolate(q, scale_factor=2.0, mode="bilinear", align_corners=False)), dim=1
            )
        )
        return self.end(
            torch.cat(
                (x, fn.interpolate(z, scale_factor=2.0, mode="bilinear", align_corners=False)), dim=1
            )
        )


def conv(a, b, k=(3, 3)):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=(k[0] // 2, k[1] // 2), bias=False), nn.BatchNorm2d(b), nn.ReLU()
    )


class Patches:
    def __init__(self, clip, side):
        self.k = clip.key
        self.height = dec.ROWS if side else projection.WIDTH
        if side:
            self.x = np.load(clip.side, mmap_mode="r")
        else:
            self.x = dec.ground_features(np.load(clip.ground, mmap_mode="r"))
        self.y = clip.lines(side, self.x.shape[1])
        if side:
            self.y[self.x[:, :, 4] < 16] = 0
        self.ix = np.column_stack(np.nonzero(self.y))

    def get(self, rng, random, valid):
        # Keep the same longitudinal area out of the training batches.
        for _ in range(256):
            if random or not len(self.ix):
                y = rng.integers(0, self.x.shape[0])
                x = rng.integers(60, self.x.shape[1] - 61)
            else:
                y, x = self.ix[rng.integers(0, len(self.ix))]
            if valid and not (100 < x % 4200 < 585) or not valid and x % 4200 <= 750:
                continue
            if x < 110 or x + 106 >= self.x.shape[1]:
                continue
            top = int((y // self.height) * self.height)
            y = int(np.clip(y - rng.integers(10, 55), top, top + self.height - 64))
            x = int(x - rng.integers(10, 87))
            return self.x[y : y + 64, x : x + 96], self.y[y : y + 64, x : x + 96]
        return self.get(rng, True, valid)


def sample(data, rng, n, valid=False):
    xx = []
    yy = []
    pos = [z for z in data if len(z.ix) > 0]
    for i in range(n):
        random = rng.random() < 0.3
        sub = data if random else pos
        a, b = sub[rng.integers(len(sub))].get(rng, random, valid)
        if not valid:
            if rng.random() < 0.5:
                a = a[:, ::-1]
                b = b[:, ::-1]
            if rng.random() < 0.5:
                a = a[::-1]
                b = b[::-1]
            a = a.astype("f")
            a[:, :, :3] *= rng.uniform(0.72, 1.24)
            if rng.random() < 0.8:
                a[:, :, :3] = a[:, :, rng.permutation(3)]
            a[:, :, 4] *= rng.uniform(0.75, 1.25)
            a[:, :, :4] += rng.normal(0, 2.25, a[:, :, :4].shape)
        xx.append(a)
        yy.append(b)
    X = torch.from_numpy(np.stack(xx)).float().permute(0, 3, 1, 2) / 128
    y = torch.from_numpy(np.stack(yy)[:, None]).float() / 255
    y = fn.max_pool2d(y, 3, 1, 1)
    return X, y


def train_traces(clips, out, side):
    cv2.setNumThreads(1)
    torch.manual_seed(312)
    torch.set_num_threads(4)
    rng = np.random.default_rng(7)
    cases = [Patches(clips[k], side) for k in MANIFEST["traces"]]
    name = "trace_side" if side else "trace_ground"
    weights = out / (name + ".pt")
    print([(x.k, len(x.ix)) for x in cases], flush=True)
    net = TraceNet().to(memory_format=torch.channels_last)
    epochs, steps = (16, 46) if side else (22, 48)
    size = 20
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0045, epochs=epochs, steps_per_epoch=steps, pct_start=0.15
    )
    val = [sample(cases, rng, 24, True) for i in range(8)]
    best = 0
    t = time.time()
    for epoch in range(epochs):
        net.train()
        for i in range(steps):
            x, y = sample(cases, rng, size)
            opt.zero_grad(set_to_none=True)
            y = y[:, :, 4:-4, 4:-4]
            p = net(x)[:, :, 4:-4, 4:-4]
            loss = fn.binary_cross_entropy_with_logits(p, y, pos_weight=p.new_tensor(3.0))
            loss += 0.33 * (1 - (2 * (p.sigmoid() * y).sum() + 1) / (p.sigmoid().sum() + y.sum() + 1))
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            net.eval()
            a = b = c = 0
            for x, y in val:
                pred = net(x)[:, :, 4:-4, 4:-4] > 0.25
                y = y[:, :, 4:-4, 4:-4] > 0.5
                a += int(pred.sum())
                b += int(y.sum())
                c += int((pred & y).sum())
            f1 = 2 * c / (a + b)
            print(
                epoch + 1,
                round(float(loss.detach()), 4),
                a,
                b,
                c,
                round(f1, 5),
                round(time.time() - t, 2),
                flush=True,
            )
            if f1 > best:
                best = f1
                torch.save(net.state_dict(), weights)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 5, cases[0].height, 1024),
        str(out / (name + ".onnx")),
        opset_version=17,
        dynamo=False,
        input_names=["field"],
        output_names=["lines"],
        dynamic_axes={"field": {0: "n", 3: "width"}, "lines": {0: "n", 3: "width"}},
    )
    print("done", best)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(conv(3, 10), conv(10, 10))
        self.second = nn.Sequential(nn.MaxPool2d(2), conv(10, 16), conv(16, 16))
        self.third = nn.Sequential(nn.MaxPool2d(2), conv(16, 24), conv(24, 24))
        self.fourth = nn.Sequential(nn.MaxPool2d(2), conv(24, 32), conv(32, 32), conv(32, 32))
        self.coarse = nn.Sequential(conv(56, 24), conv(24, 24))
        self.fine = nn.Sequential(conv(40, 16))
        self.final = nn.Sequential(conv(26, 12), nn.Conv2d(12, 3, 1))

    def forward(self, x):
        def merge(x, y):
            return torch.cat(
                [x, fn.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)], 1
            )

        a = self.first(x)
        b = self.second(a)
        c = self.third(b)
        d = self.fourth(c)
        e = self.coarse(merge(c, d))
        f = self.fine(merge(b, e))
        return self.final(merge(a, f))


def minimap(ground):
    return cv2.resize(ground, (ground.shape[1] // 2, 128), interpolation=cv2.INTER_AREA)


def labels(clip, n):
    t0 = clip.offset
    # Ground plane is sampled at the center of each four-row exposure bin.
    start = t0 * 150 - 0.375
    out = np.zeros((128, n, 3), "u1")
    Y = np.arange(128)[:, None] + 0.5
    for m in reference(clip.chart):
        if not m.kind.endswith("slide"):
            continue
        t, x, w = m.time, m.lane, m.width
        for t1, x1, w1, _ in m.joints:
            if t1 > t:
                left = max(0, round(start + 150 * t))
                right = min(n, round(start + 150 * t1))
                if right > left:
                    a = np.clip((np.arange(left, right) - start - 150 * t) / (150 * (t1 - t)), 0, 1)
                    span = w + a * (w1 - w)
                    dx = abs(Y - (x + a * (x1 - x) + 0.5 * span) * 8)
                    z = out[:, left:right]
                    z[:, :, 0] = np.maximum(z[:, :, 0], np.uint8(np.exp(-0.5 * (dx / 1.25) ** 2) * 255))
                    z[:, :, 1] = np.maximum(z[:, :, 1], np.uint8((dx <= 4 * span) * 255))
                    np.copyto(z[:, :, 2], np.uint8(span * 15)[None, :], where=dx < 2)
            t, x, w = t1, x1, w1
    return out


class Case:
    def __init__(self, clip):
        self.im = minimap(np.load(clip.ground, mmap_mode="r"))
        self.labels = labels(clip, self.im.shape[1])
        self.steps = np.flatnonzero(np.any(self.labels[:, :, 0] > 125, axis=0))

    def sample(self, rng):
        n = 112
        x = int(np.clip(rng.choice(self.steps) - rng.integers(0, n), 0, self.im.shape[1] - n))
        im = self.im[:, x : x + n]
        labels = self.labels[:, x : x + n]
        if rng.random() < 0.5:
            im = im[::-1]
            labels = labels[::-1]
        if rng.random() < 0.5:
            im = im[:, ::-1]
            labels = labels[:, ::-1]
        return im, labels


def get(data, rng, n, augment):
    xs, ys = zip(*(data[rng.integers(len(data))].sample(rng) for j in range(n)))
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 128
    if augment:
        x *= torch.rand((n, 3, 1, 1)) * 0.22 + 0.89
        x *= torch.rand((n, 1, 1, 1)) * 0.3 + 0.82
    y = torch.from_numpy(np.stack(ys)).permute(0, 3, 1, 2).float()
    return x, y


def loss(logits, y):
    raw = logits
    soft = raw[:, :2]
    target = y[:, :2] / 255
    base = fn.binary_cross_entropy_with_logits(
        soft, target, weight=(1 + target * torch.tensor([3.0, 0.8]).view(1, 2, 1, 1)), reduction="none"
    )
    pred = soft.sigmoid()
    dice = 2 * (pred * target).sum((0, 2, 3)) / (pred.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1.0)
    a = raw[:, 2]
    b = y[:, 2] / 15
    ok = b > 0
    # Regress width in column units only near a true center.
    reg = fn.smooth_l1_loss((a * 2 + 3.5)[ok], b[ok], beta=0.35)
    return base.mean() + 0.35 * (1 - dice).mean() + 0.18 * reg


@torch.no_grad()
def check(model, val):
    model.eval()
    a = b = c = d = e = 0.0
    ap = bp = cp = 0.0
    for x, y in val:
        raw = model(x)
        t = y[:, 0] > 128
        p = raw[:, 0] > 0
        a += int(t.sum())
        b += int(p.sum())
        c += int((t & p).sum())
        oa = y[:, 2] > 0
        d += float((raw[:, 2] * 2 + 3.5 - y[:, 2] / 15)[oa].abs().sum())
        e += int(oa.sum())
        t = y[:, 1] > 128
        p = raw[:, 1] > 0
        ap += int(t.sum())
        bp += int(p.sum())
        cp += int((t & p).sum())
    return 2 * c / (a + b), d / e, 2 * cp / (ap + bp)


def train_ribbons(clips, out):
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(73580)
    rng = np.random.default_rng(450)
    hold = MANIFEST["validation"]
    v = [Case(clips[k]) for k in hold]
    train = [Case(clip) for k, clip in clips.items() if k not in hold]
    print("cases", len(train), len(v), "px", sum(len(a.steps) for a in train), flush=True)
    val = [get(v, rng, 16, False) for _ in range(10)]
    model = Fusion().to(memory_format=torch.channels_last)
    steps = 72
    epochs = 24
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0035, epochs=epochs, steps_per_epoch=steps, pct_start=0.12
    )
    best = -1
    start = time.monotonic()
    for ep in range(epochs):
        model.train()
        for _ in range(steps):
            x, y = get(train, rng, 12, True)
            opt.zero_grad(set_to_none=True)
            er = loss(model(x), y)
            er.backward()
            opt.step()
            sched.step()
        f, mae, body = check(model, val)
        print(
            ep + 1,
            round(float(er.detach()), 5),
            *[round(z, 5) for z in (f, mae, body)],
            round(time.monotonic() - start, 2),
            flush=True,
        )
        score = f + 0.5 * body - 0.25 * mae
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "ribbon.pt")
    model.load_state_dict(torch.load(out / "ribbon.pt", weights_only=True, map_location="cpu"))
    model.eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 128, 1024),
        str(out / "ribbon.onnx"),
        opset_version=17,
        dynamo=False,
        input_names=["track"],
        output_names=["estimates"],
        dynamic_axes={"track": {3: "time"}, "estimates": {3: "time"}},
    )
    print("exported", best, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--option-root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(".cache/geometry"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=["all", "ground", "side", "ribbon"], default="all")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    model = args.model
    keys = MANIFEST["clips"] if model in ("ribbon", "all") else MANIFEST["traces"]
    clips = {
        k: Clip(
            k,
            args.data,
            args.option_root,
            args.cache,
            model in ("side", "all") and k in MANIFEST["traces"],
        )
        for k in keys
    }
    if model in ("ground", "all"):
        train_traces(clips, args.out, False)
    if model in ("side", "all"):
        train_traces(clips, args.out, True)
    if model in ("ribbon", "all"):
        train_ribbons(clips, args.out)


if __name__ == "__main__":
    main()
