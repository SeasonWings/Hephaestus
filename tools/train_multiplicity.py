"""Train a cap-conditioned strand count and its local occupancy map."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hephaestus import media, projection
from hephaestus.multiplicity import CENTERS, DELTA, RATE, evidence, shrink
from hephaestus.project import fingerprint
from tools.labels import reference
from tools.train_steady import SAMPLES


def samples(chart, offset):
    db = defaultdict(list)
    for note in reference(chart):
        if not note.kind.endswith("slide") or not note.joints:
            continue
        q = np.array(
            [(note.time + offset, note.lane, note.width)]
            + [(t + offset, x, w) for t, x, w, _ in note.joints]
        )
        if q[-1, 0] - q[0, 0] < 0.01:
            continue
        for sign in (-1, 1):
            line = q[::sign]
            t, x, width = line[0]
            if x < 0 or x + width > 16:
                continue
            db[round(t * projection.HZ), int(x), int(width), sign].append(line)
    return db


def prepare(k, args):
    item = SAMPLES["clips"][k]
    dest = args.cache / (k + ".npz")
    chart = args.option_root / item["chart"]
    clip = args.data / item["source"]
    if fingerprint(chart) != item["chart_sha256"] or fingerprint(clip) != item["video_sha256"]:
        raise ValueError(f"Source pair {k} differs from the training manifest")
    if dest.is_file():
        return
    source = media.probe(clip)
    field = projection.calibrate(clip, source, item["speed"])
    full, _, _ = projection.scan(clip, source, field)
    arr = shrink(full)
    db = samples(chart, item["offset"])
    if not db:
        return
    items, image, gt, launches = training_data(arr, db)
    np.savez_compressed(dest, x=image, y=gt, z=launches, items=items)
    print(k, len(image), int(launches[:, 0].sum()), time.strftime("%H:%M:%S"), flush=True)


def training_data(arr, db):
    items = np.array(list(db), "i4")
    image = evidence(arr, items)
    n = len(items)
    gt = np.zeros((n, 48, 32, 2), "u1")
    launches = np.zeros((n, 8), dtype="u1")
    for i, (key, lines) in enumerate(db.items()):
        _tick, x, wd, sg = key
        t = np.maximum(0, DELTA / RATE)
        total = np.zeros((len(t), 32), "f")
        for line in lines:
            when = (line[:, 0] - line[0, 0]) * sg
            active = t <= when[-1] + 0.001
            center = line[:, 1] + line[:, 2] / 2
            dx = np.interp(t, when, center) - x - 0.5 * wd + 8
            loc = np.exp(-0.5 * ((dx[:, None] - CENTERS[None]) / 0.43) ** 2)
            total += loc * active[:, None]
        gt[i, ..., 0] = np.round(255 * np.clip(total, 0, 1))
        gt[i, ..., 1] = np.round(255 * np.clip(total - 0.86, 0, 1))
        launches[i] = len(lines) > np.arange(1, 9)
    return items, image, gt, launches


class Bank:
    def __init__(self, keys, cache):
        db = []
        for k in keys:
            src = cache / (k + ".npz")
            if src.is_file():
                a = np.load(src)
                db.append(tuple(a[q] for q in ("x", "y", "z")))
        self.images, self.labels, self.counts = [torch.from_numpy(np.concatenate(v)) for v in zip(*db)]

    def get(self, batch, aug=False):
        x = self.images[batch].permute(0, 3, 1, 2).float() / 255
        y = self.labels[batch].permute(0, 3, 1, 2).float() / 255
        z = self.counts[batch].float()
        if aug:
            if torch.rand(()) < 0.5:
                x = x.flip(-1)
                y = y.flip(-1)
            dr = int(torch.randint(-1, 2, ()))
            x[:, :3] = torch.roll(x[:, :3], dr, 2)
            y = torch.roll(y, dr, 2)
            x[:, :3] *= 0.81 + 0.36 * torch.rand(len(batch), 1, 1, 1)
            if torch.rand(()) < 0.16:
                x[:, :3] = F.avg_pool2d(x[:, :3], 3, stride=1, padding=1)
        return x, y, z


def layer(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(
            a, b, k, stride=s, padding=(k // 2 if type(k) == int else (k[0] // 2, k[1] // 2)), bias=False
        ),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(layer(4, 12, (3, 5), (1, 3)), layer(12, 12))
        self.m1 = nn.Sequential(layer(12, 20, 3, 2), layer(20, 20))
        self.m2 = nn.Sequential(layer(20, 32, 3, 2), layer(32, 32))
        self.m3 = nn.Sequential(layer(32, 52, 3, 2), layer(52, 52))
        self.m4 = nn.Sequential(layer(52, 80, 3, 2), layer(80, 80))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(80 * 6, 64), nn.SiLU(), nn.Linear(64, 8)
        )
        self.u2 = nn.Sequential(layer(32 + 52, 28), layer(28, 24))
        self.u1 = nn.Sequential(layer(20 + 24, 20), layer(20, 16))
        self.tail = nn.Sequential(layer(12 + 16, 12), nn.Conv2d(12, 2, 1))

    def forward(self, x):
        a = self.stem(x)
        b = self.m1(a)
        c = self.m2(b)
        d = self.m3(c)
        count = self.head(self.m4(d))

        def up(x, y):
            return torch.cat([x, F.interpolate(y, scale_factor=2.0, mode="nearest")], 1)

        c = self.u2(up(c, d))
        b = self.u1(up(b, c))
        return count, self.tail(up(a, b))


def loss(model, x, y, z):
    count, image = model(x)
    w = torch.tensor([1.2, 0.92, 0.74, 0.55, 0.5, 0.44, 0.4, 0.4])
    a = F.binary_cross_entropy_with_logits(count, z, weight=w, reduction="none")
    b = F.binary_cross_entropy_with_logits(image, y, weight=(1 + 7 * y))
    pos = image.sigmoid()
    axis = (0, 2, 3)
    dice = 1 - (2 * (pos * y).sum(axis) + 1) / ((pos + y).sum(axis) + 1)
    return a.sum(1).mean() + b * 0.94 + 0.52 * dice.mean()


@torch.no_grad()
def check(m, bank):
    m.eval()
    got = []
    match = []
    for ids in torch.arange(len(bank.images)).split(64):
        x, y, _ = bank.get(ids)
        a, s = m(x)
        b, r = m(x.flip(-1))
        pred = (a + b) / 2
        heat = (s + r.flip(-1)) / 2
        got.append(pred)
        match.append((2 * ((heat > 0) & (y > 0.4)).sum(), (heat > 0).sum() + (y > 0.4).sum()))
    logit = torch.cat(got)
    truth = bank.counts

    def f1(pred, gt):
        return float(2 * (pred & gt).sum() / (pred.sum() + gt.sum()))

    pred = logit > 0
    s = f1(pred, truth)
    d = sum(x for x, y in match) / sum(y for x, y in match)
    same = float((pred.sum(1) == truth.sum(1)).float().mean())
    return np.array([s, float(d), same, f1(pred[:, 0], truth[:, 0]), f1(logit[:, 0] > 1.7, truth[:, 0])])


def train(args):
    n = 45
    cv2.setNumThreads(1)
    for k in SAMPLES["train"] + SAMPLES["validation"]:
        prepare(k, args)
    torch.manual_seed(15211)
    torch.set_num_threads(4)
    x = Bank(SAMPLES["train"], args.cache)
    v = Bank(SAMPLES["validation"], args.cache)
    print(len(x.images), len(v.images), int(x.counts[:, 0].sum()), flush=True)
    model = Estimator().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    batch = 42
    epochs = n
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0032, epochs=n, steps_per_epoch=(len(x.images) + batch - 1) // batch, pct_start=0.08
    )
    start = time.perf_counter()
    best = -1
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x.images)).split(batch):
            err = loss(model, *x.get(ids, True))
            opt.zero_grad()
            err.backward()
            opt.step()
            sched.step()

        p = check(model, v)
        s = p[0] + p[2] + 0.4 * p[1]
        if s > best:
            torch.save(model.state_dict(), args.cache / "count.pt")
            best = s
        print(
            epoch,
            round(time.perf_counter() - start, 1),
            round(float(err.detach()), 4),
            np.round(p, 4),
            round(best, 4),
            flush=True,
        )
    model.load_state_dict(torch.load(args.cache / "count.pt", weights_only=True))
    model.eval()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(
        model,
        torch.zeros((2, 4, 48, 96)),
        str(args.out / "multiplicity.onnx"),
        opset_version=17,
        input_names=["image"],
        output_names=["count", "hot"],
        dynamic_axes={"image": {0: "batch"}, "count": {0: "batch"}, "hot": {0: "batch"}},
        dynamo=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/multiplicity"))
    parser.add_argument("--out", type=Path, default=Path(".cache/trajectory-models"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train(args)
