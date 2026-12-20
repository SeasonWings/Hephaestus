"""Train independent 2D ground and standard-height AIR geometric estimators.

Use python -m tools.train_profiles. Only the offline trainer reads paired charts.
"""

import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from hephaestus import ribbon
from tools.labels import air_reference, reference
from tools.train_steady import SAMPLES, layers


def configure():
    cv2.setNumThreads(1)
    torch.set_num_threads(5)
    torch.manual_seed(95170)


def labels(chart, offset, n, air=False):
    dst = np.zeros((n, 128, 9), "u1")
    items = air_reference(chart) if air else reference(chart)
    cols = (np.arange(128) + 0.5) / 8
    for a in items:
        if not a.joints:
            continue
        if air:
            if a.kind not in ("S", "H"):
                continue
        elif a.kind not in ("slide", "exslide"):
            continue
        p = np.array([(a.time, a.lane, a.width, True), *a.joints])
        y = p[:, 0] * 150 + offset * 150 - 0.375
        first = max(int(np.ceil(y[0])), 0)
        last = min(n, int(np.ceil(y[-1])))
        if first >= last:
            continue
        x = p[:, 1] + p[:, 2] / 2
        t = np.arange(first, last)
        u = np.interp(t, y, x)
        wid = np.interp(t, y, p[:, 2])
        if air:
            heights = np.interp(t, y, [a.start_height, *a.heights])
            valid = abs(heights - 5) < 0.26
        else:
            valid = np.ones(len(t), bool)
        delta = cols - u[:, None]
        dist = np.abs(delta)
        part = dst[first:last]

        def add(j, pred, part=part, valid=valid):
            np.maximum(
                part[:, :, j],
                np.rint(pred * valid[:, None] * 255).astype("u1"),
                out=part[:, :, j],
            )

        near = (dist < 0.32) & valid[:, None]
        add(0, np.exp(-0.5 * (dist / 0.112) ** 2))
        add(1, np.clip(0.5 + (wid[:, None] / 2 - dist) * 8, 0, 1))
        add(2, np.exp(-0.5 * ((dist - wid[:, None] / 2) / 0.105) ** 2))
        for i, (t0, cc, flag) in enumerate(zip(y, x, p[:, 3])):
            if i and not flag and i != len(y) - 1:
                continue
            t1 = max(0, int(t0) - 4)
            t2 = min(n, int(t0) + 6)
            if t1 >= t2:
                continue
            v = np.exp(
                -0.5 * (((np.arange(t1, t2)[:, None] - t0) / 1.12) ** 2 + ((cols - cc) / 0.183) ** 2)
            )
            ind = 3 if not i else 4 if i == len(y) - 1 else 5
            dst[t1:t2, :, ind] = np.maximum(dst[t1:t2, :, ind], np.uint8(v * 255))
        # Width, signed subpixel offset, and direction near a physical ridge.
        np.copyto(part[:, :, 6], np.rint(wid[:, None] * 15).astype("u1"), where=near)
        np.copyto(
            part[:, :, 7],
            np.clip(np.rint(128 - 320 * delta), 0, 255).astype("u1"),
            where=near,
        )
        speed = (np.interp(t + 2, y, x) - np.interp(t - 2, y, x)) * 150 / 4
        np.copyto(
            part[:, :, 8],
            np.rint(128 + 70 * np.arctan(speed[:, None] / 25)).astype("u1"),
            where=near,
        )
    return dst


def prep(k, air, args):
    file = args.cache / (("s-" if air else "g-") + k + ".npy")
    if file.exists():
        return file
    chart, offset, ground, high = layers(k, args.data, args.option_root, args.cache)
    f = high if air else ground
    im = ribbon.features(f).transpose(1, 0, 2)
    out = labels(chart, offset, len(im), air)
    stack = np.concatenate((im, out), axis=2)
    np.save(file, stack)
    return file


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def c(a, b, k=3):
            return nn.Sequential(nn.Conv2d(a, b, k, 1, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())

        def down(a, b):
            return nn.Sequential(nn.MaxPool2d(2), c(a, b), c(b, b))

        self.one = nn.Sequential(c(3, 12), c(12, 12))
        self.two = down(12, 16)
        self.three = down(16, 28)
        self.four = down(28, 48)
        self.five = nn.Sequential(down(48, 64), c(64, 64), c(64, 64))
        self.up4 = nn.Sequential(c(112, 48), c(48, 36))
        self.up3 = nn.Sequential(c(64, 32), c(32, 24))
        self.up2 = nn.Sequential(c(40, 24), c(24, 16))
        self.up1 = nn.Sequential(c(28, 20), c(20, 16), nn.Conv2d(16, 9, 1))

    def forward(self, x):
        def merge(a, b):
            return torch.cat(
                [
                    a,
                    F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False),
                ],
                1,
            )

        a = self.one(x)
        b = self.two(a)
        d = self.three(b)
        e = self.four(d)
        q = self.up4(merge(e, self.five(e)))
        z = self.up3(merge(d, q))
        v = self.up2(merge(b, z))
        return self.up1(merge(a, v))


class Dataset:
    def __init__(self, k, air, args):
        file = prep(k, air, args)
        self.mat = np.load(file, mmap_mode="r")
        self.all = np.flatnonzero(self.mat[:, :, 3:6].max((1, 2)) > 120)
        self.dense = np.flatnonzero(self.mat[:, :, 3].max(1) > 120)
        self.half = np.flatnonzero(self.mat[:, :, 0].max(1) > 128)

    def sample(self, rng):
        a = float(rng.random())
        pts = self.half if a < 0.5 else self.dense if a < 0.7 else self.all
        n = 128
        start = max(
            0,
            min(
                len(self.mat) - n,
                (rng.choice(pts) if len(pts) else rng.integers(len(self.mat))) - rng.integers(n),
            ),
        )
        q = self.mat[start : start + n]
        if rng.random() < 0.5:
            q = q[:, ::-1].copy()
            q[:, :, 10:] = 255 - q[:, :, 10:]
        return q


def prep_batch(ds, n, rng, aug=True):
    batch = np.stack([ds[rng.integers(len(ds))].sample(rng) for _ in range(n)])
    data = torch.from_numpy(batch).permute(0, 3, 1, 2).float()
    x, y = data[:, :3] / 128, data[:, 3:]
    if aug:
        x *= 0.87 + 0.24 * torch.rand(n, 3, 1, 1)
        x *= 0.82 + 0.33 * torch.rand(n, 1, 1, 1)
    return x, y


def loss(logits, y):
    target = y[:, :6] / 255
    raw = logits[:, :6]
    multiplier = 1 + target * torch.tensor([2.0, 0.6, 2.0, 16.0, 19.0, 17.0]).view(1, 6, 1, 1)
    bce = F.binary_cross_entropy_with_logits(raw, target, weight=multiplier, reduction="none")
    prob = raw.sigmoid()
    dice = (2 * (prob * target).sum((0, 2, 3)) + 1) / ((prob + target).sum((0, 2, 3)) + 1)
    main = (bce.mean((0, 2, 3)) + 0.30 * (1 - dice)) * torch.tensor([1.3, 1.2, 0.55, 0.5, 0.5, 0.4])
    keep = y[:, 6:7] > 0
    norm = torch.stack((y[:, 6] / 30 - 1.9, (y[:, 7] - 128) / 96, (y[:, 8] - 128) / 80), 1)
    reg = F.smooth_l1_loss(logits[:, 6:], norm, beta=0.18, reduction="none")
    err = ((reg * keep).sum((0, 2, 3)) / keep.sum().clamp(min=1)) * torch.tensor([0.16, 0.072, 0.12])
    return main.mean() + err.sum()


@torch.no_grad()
def check(model, data):
    totals = 0
    tot = 0
    for x, y in data:
        raw = model(x)
        m = raw[:, :6] > 0
        t = y[:, :6] > 127
        delta = (m & t).sum((0, 2, 3)) * 2
        all0 = m.sum((0, 2, 3)) + t.sum((0, 2, 3))
        j = y[:, 6] > 0
        de = ((raw[:, 6] * 2 + 3.8 - y[:, 6] / 15).abs() * j).sum()
        loc = ((raw[:, 7] * 0.3 - (y[:, 7] - 128) / 320).abs() * j).sum()
        totals = totals + torch.cat([delta, de.view(1), loc.view(1)])
        tot = tot + torch.cat([all0, j.sum().repeat(2)])
    return (totals / tot.clamp(min=1)).numpy()


def train(args, air):
    epochs, steps = 36, 110
    configure()
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    name = "profile_sky" if air else "profile_ground"
    val = [Dataset(k, air, args) for k in SAMPLES["validation"]]
    train = [Dataset(k, air, args) for k in SAMPLES["train"]]
    rng = np.random.default_rng(14818)
    v = [prep_batch(val, 8, rng, False) for _ in range(16)]
    print(
        "training",
        len(train),
        len(val),
        sum(len(a.half) for a in train),
        name,
        flush=True,
    )
    model = Net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=epochs, steps_per_epoch=steps, pct_start=0.11
    )
    best = -10
    started = time.monotonic()
    for ep in range(epochs):
        model.train()
        for i in range(steps):
            x, y = prep_batch(train, 10, rng)
            l = loss(model(x), y)
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
        model.eval()
        score = check(model, v)
        s = (
            score[0]
            + score[1]
            + score[2] * 0.3
            + score[3:6].sum() * 0.28
            - score[6] * 0.16
            - score[7] * 0.5
        )
        if s > best:
            best_state = copy.deepcopy(model.state_dict())
            best = s
        print(
            ep + 1,
            round(time.monotonic() - started, 1),
            round(float(l.detach()), 4),
            np.round(score, 4),
            round(float(s), 5),
            flush=True,
        )

    model.load_state_dict(best_state)
    export(model, args.out / (name + ".onnx"))


def export(model, dest):
    example = torch.rand((1, 3, 128, 128))
    torch.onnx.export(
        model,
        example,
        str(dest),
        opset_version=17,
        dynamo=False,
        input_names=["strip"],
        output_names=["scores"],
        dynamic_axes={"strip": {2: "time"}, "scores": {2: "time"}},
    )
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    session = ort.InferenceSession(str(dest), config, providers=["CPUExecutionProvider"])
    result = session.run(None, {"strip": example.numpy()})[0]
    np.testing.assert_allclose(result, model(example).detach().numpy(), rtol=1e-4, atol=4e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/trajectory"))
    parser.add_argument("--out", type=Path, default=Path(".cache/trajectory-models"))
    parser.add_argument("--layer", choices=["both", "ground", "sky"], default="both")
    args = parser.parse_args()
    for name in ("ground", "sky"):
        if args.layer in ("both", name):
            train(args, name == "sky")
