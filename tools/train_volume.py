"""Train multi-view AIR localization. Only this offline tool reads paired charts."""

import argparse
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hephaestus import airview, media, projection
from hephaestus.project import fingerprint
from hephaestus.volume import VHZ, VOX_X, VOX_Z, features
from tools.labels import air_reference
from tools.train_steady import SAMPLES


def labels(chart, offset, length):
    data = np.zeros((length, 24, 32, 8), "u1")
    xx = VOX_X[None, None, :]
    zz = VOX_Z[None, :, None]
    for a in air_reference(chart):
        if a.kind not in ("S", "H") or not a.joints:
            continue
        p = np.array([(a.time, a.lane, a.width, True), *a.joints], float)
        u = p[:, 0] + offset
        x = p[:, 1] + 0.5 * p[:, 2]
        z = np.array([a.start_height, *a.heights]) - 1
        lo = max(0, round(u[0] * VHZ))
        hi = min(length, round(u[-1] * VHZ) + 1)
        if hi <= lo:
            continue
        t = np.arange(lo, hi) / VHZ
        centers = np.interp(t, u, x)
        heights = np.interp(t, u, z)
        widths = np.interp(t, u, p[:, 2])
        dx = centers[:, None, None] - xx
        dz = heights[:, None, None] - zz
        r2 = (dx / 0.34) ** 2 + (dz / 0.37) ** 2
        point = np.rint(255 * np.exp(-0.5 * r2)).astype("u1")
        m = data[lo:hi]
        near = (point > m[:, :, :, 0]) & (point > 34)
        np.maximum(m[:, :, :, 0], point, out=m[:, :, :, 0])
        for j, feat in enumerate(
            (
                np.clip(128 + 150 * dx, 1, 255),
                np.clip(128 + 150 * dz, 1, 255),
                widths[:, None, None] * 15,
            ),
            1,
        ):
            np.copyto(m[:, :, :, j], np.rint(feat).astype("u1"), where=near)
        if a.kind == "S" and (np.ptp(z) > 0.1 or z[0] != 4):
            np.maximum(m[:, :, :, 7], point, out=m[:, :, :, 7])
        for j, (u0, x0, z0) in enumerate(zip(u, x, z)):
            if 0 < j < len(z) - 1 and not p[j, 3]:
                continue
            iy = round(u0 * VHZ)
            start = max(0, iy - 3)
            end = min(length, iy + 4)
            if end <= start:
                continue
            indicator = 4 if j == 0 else 5 if p[j, 3] else 6
            dt = (np.arange(start, end) - u0 * VHZ)[:, None, None]
            value = np.rint(
                255 * np.exp(-0.5 * ((dt / 0.94) ** 2 + ((xx - x0) / 0.46) ** 2 + ((zz - z0) / 0.48) ** 2))
            ).astype("u1")
            arr = data[start:end, :, :, indicator]
            np.maximum(arr, value, out=arr)
    return data


def prepare(k, args):
    item = SAMPLES["clips"][k]
    path = args.cache / (k + ".npy")
    truth = args.cache / (k + "-gt.npz")
    chart = args.option_root / item["chart"]
    clip = args.data / item["source"]
    if fingerprint(chart) != item["chart_sha256"] or fingerprint(clip) != item["video_sha256"]:
        raise ValueError(f"Source pair {k} differs from the training manifest")
    if not path.is_file():
        source = media.probe(clip)
        field = projection.calibrate(clip, source, item["speed"])
        camera = airview.CameraSamples(field, source.duration)
        with av.open(str(clip)) as video:
            video.streams.video[0].cctx.thread_count = 3
            for frame in video.decode(video=0):
                camera.add(frame.time - source.origin, media.picture(frame))
        view = camera.finish()
        np.save(path, features(view))
    if not truth.is_file():
        data = labels(chart, item["offset"], len(np.load(path, mmap_mode="r")))
        ids = np.flatnonzero(data.max((1, 2, 3)) > 0)
        np.savez_compressed(truth, ids=ids, values=data[ids])
    return Frames(k, args.cache)


class Frames:
    def __init__(self, k, cache):
        self.input = np.load(cache / (k + ".npy"), mmap_mode="r")
        values = np.load(cache / (k + "-gt.npz"))
        self.ids = values["ids"]
        self.labels = values["values"]
        self.silent = self.ids[self.labels[:, :, :, 6].max((1, 2)) > 128]
        self.alt = self.ids[self.labels[:, :, :, 7].max((1, 2)) > 128]
        self.triggers = self.ids[self.labels[:, :, :, 4:7].max((1, 2, 3)) > 128]

    def draw(self, rng):
        dt = 48
        u = rng.random()
        if u < 0.18 and len(self.silent):
            idx = rng.choice(self.silent)
        elif u < 0.5 and len(self.alt):
            idx = rng.choice(self.alt)
        elif u < 0.76 and len(self.triggers):
            idx = rng.choice(self.triggers)
        elif u < 0.96 and len(self.ids):
            idx = rng.choice(self.ids)
        else:
            idx = rng.integers(len(self.input))
        lo = np.clip(idx - rng.integers(dt), 0, len(self.input) - dt)
        hi = lo + dt
        x = self.input[lo:hi]
        y = np.zeros((dt, 24, 32, 8), "u1")
        i, j = np.searchsorted(self.ids, [lo, hi])
        y[self.ids[i:j] - lo] = self.labels[i:j]
        if rng.random() < 0.5:
            x = x[:, :, ::-1]
            y = y[:, :, ::-1]
            y[:, :, :, 1] = np.where(y[:, :, :, 1] > 0, 256 - y[:, :, :, 1].astype("i2"), 0)
        return x, y


def batch(bank, rng, n, augment=False):
    frame, truth = zip(*(bank[rng.integers(len(bank))].draw(rng) for _ in range(n)))
    xs = torch.from_numpy(np.stack(frame)).permute(0, 4, 1, 2, 3).float() / 190
    if augment:
        xs *= torch.rand((n, 1, 1, 1, 1)) * 0.5 + 0.72
        xs *= torch.rand((n, 5, 1, 1, 1)) * 0.24 + 0.88
    ys = torch.from_numpy(np.stack(truth)).permute(0, 4, 1, 2, 3).float()
    return xs, ys


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def cv(a, b, k=3):
            return nn.Sequential(
                nn.Conv3d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm3d(b), nn.SiLU()
            )

        def down(a, b):
            return nn.Sequential(nn.MaxPool3d(2), cv(a, b), cv(b, b))

        self.hi = nn.Sequential(cv(5, 8), cv(8, 8))
        self.m1 = down(8, 16)
        self.m2 = down(16, 28)
        self.lo = nn.Sequential(down(28, 48), cv(48, 48))
        self.r2 = nn.Sequential(cv(76, 32), cv(32, 16))
        self.r1 = nn.Sequential(cv(32, 16), cv(16, 8))
        self.tail = nn.Sequential(cv(16, 12), nn.Conv3d(12, 8, 1))

    def forward(self, x):
        def up(a, b):
            return torch.cat((a, F.interpolate(b, scale_factor=2.0, mode="nearest")), dim=1)

        a = self.hi(x)
        b = self.m1(a)
        c = self.m2(b)
        d = self.lo(c)
        c = self.r2(up(c, d))
        b = self.r1(up(b, c))
        return self.tail(up(a, b))


def loss(p, y):
    axis = (0, 2, 3, 4)
    raw = p[:, [0, 4, 5, 6, 7]]
    tr = y[:, [0, 4, 5, 6, 7]] / 255
    weight = torch.tensor([7, 40, 38, 245, 17], dtype=torch.float32).view(1, 5, 1, 1, 1)
    importance = torch.tensor([1.6, 0.8, 0.85, 0.8, 1.2])
    bce = F.binary_cross_entropy_with_logits(raw, tr, reduction="none", weight=(1 + weight * tr))
    pred = raw.sigmoid()
    dice = (2 * (pred * tr).sum(axis) + 1) / ((pred + tr).sum(axis) + 1)
    hit = y[:, 0:1] > 34
    target = torch.cat([(y[:, 1:3] - 128) / 75, (y[:, 3:4] - 60) / 36], dim=1)
    reg = (F.smooth_l1_loss(p[:, 1:4], target, reduction="none", beta=0.18) * hit).sum(
        axis
    ) / hit.sum().clamp(min=1)
    return (
        ((bce.mean(axis) + 0.35 * (1 - dice)) * importance).mean()
        + 0.084 * (reg[0] + reg[1])
        + 0.062 * reg[2]
    )


@torch.no_grad()
def check(model, batches):
    numer = 0
    denom = 0
    for x, y in batches:
        p = model(x)
        truth = y[:, [0, 4, 5, 6, 7]] > 100
        got = p[:, [0, 4, 5, 6, 7]] > 0
        dim = (0, 2, 3, 4)
        m = y[:, 0:1] > 100
        diff = ((p[:, 1:3] * 0.5 - (y[:, 1:3] - 128) / 150).abs() * m).sum(dim)
        numer = numer + torch.cat([2 * (truth & got).sum(dim), diff])
        denom = denom + torch.cat([truth.sum(dim) + got.sum(dim), m.sum().repeat(2)])
    return (numer / denom.clamp(min=1)).numpy()


def train(args):
    steps, epochs = 92, 132
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(65318)
    rng = np.random.default_rng(142)
    val = [prepare(k, args) for k in SAMPLES["validation"]]
    db = [prepare(k, args) for k in SAMPLES["train"]]
    tests = [batch(val, rng, 4) for _ in range(20)]
    model = Net().to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0036, epochs=epochs, steps_per_epoch=steps, pct_start=0.085
    )
    start = time.perf_counter()
    best = -2
    print("training", len(db), sum(len(f.ids) for f in db), flush=True)
    for ep in range(epochs):
        model.train()
        for i in range(steps):
            x, y = batch(db, rng, 6, True)
            err = loss(model(x), y)
            opt.zero_grad()
            err.backward()
            opt.step()
            sched.step()

        model.eval()
        score = check(model, tests)
        utility = (
            score[0]
            + 0.24 * (score[1] + score[2])
            + 0.14 * (score[3] + score[4])
            - 0.24 * (score[5] + score[6])
        )
        if utility > best:
            torch.save(model.state_dict(), args.cache / "volume.pt")
            best = utility
        print(
            ep,
            round(time.perf_counter() - start, 2),
            round(err.item(), 4),
            np.round(score, 4),
            round(float(utility), 4),
            flush=True,
        )
    model.load_state_dict(torch.load(args.cache / "volume.pt", weights_only=True))
    args.out.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(
        model,
        torch.zeros((1, 5, 96, 24, 32)),
        str(args.out / "volume.onnx"),
        dynamo=False,
        opset_version=17,
        input_names=["layers"],
        output_names=["heat"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/air-volume"))
    parser.add_argument("--out", type=Path, default=Path(".cache/trajectory-models"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train(args)
