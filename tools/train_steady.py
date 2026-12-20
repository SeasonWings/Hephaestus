"""Train the straight AIR-HOLD vs stationary AIR-SLIDE classifier on paired local clips."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from hephaestus import media, projection, steady
from hephaestus.project import fingerprint
from tools.labels import air_reference
from tools.train_vision import export

SAMPLES = json.loads(Path(__file__).with_name("trajectory_samples.json").read_text("utf8"))


def layers(key, data, options, cache):
    item = SAMPLES["clips"][key]
    video = data / item["source"]
    chart = options / item["chart"]
    if fingerprint(video) != item["video_sha256"] or fingerprint(chart) != item["chart_sha256"]:
        raise ValueError(f"Local pair {key} differs from the training manifest")
    folder = cache / key
    folder.mkdir(parents=True, exist_ok=True)
    planes = (folder / "strip.npy", folder / "high.npy")
    if not all(p.is_file() for p in planes):
        src = media.probe(video)
        field = projection.calibrate(video, src, item["speed"])
        image, _, _ = projection.scan(video, src, field, both=True)
        for file, plane in zip(planes, np.hsplit(image, 2)):
            np.save(file, plane)
    return (chart, item["offset"], *(np.load(p, mmap_mode="r") for p in planes))


def patches(keys, args):
    images, target = [], []
    for k in keys:
        chart, offset, strip, high = layers(k, args.data, args.option_root, args.cache)
        for note in air_reference(chart):
            if note.kind not in ("H", "S") or not note.joints:
                continue
            if note.start_height != 5 or any(z != 5 for z in note.heights):
                continue
            if any((x, wd) != (note.lane, note.width) for t, x, wd, _ in note.joints):
                continue
            start = note.time + offset
            end = note.joints[-1][0] + offset
            if end - start < 0.05 or note.lane < 0 or note.lane + note.width > 16:
                continue
            images.append(steady.patch(strip, high, start, note.lane, note.width, end))
            target.append(int(note.kind == "H"))
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255
    return x, torch.tensor(target).float()


def network():
    def conv(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())

    return nn.Sequential(
        conv(6, 16),
        conv(16, 16),
        nn.MaxPool2d(2),
        conv(16, 24),
        conv(24, 24),
        nn.MaxPool2d(2),
        conv(24, 32),
        conv(32, 32),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, 1),
    )


def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(52)
    x, y = patches(SAMPLES["train"], args)
    v, vy = patches(SAMPLES["validation"], args)
    print("Stationary training and validation examples", len(y), len(vy), flush=True)
    model = network().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    batch_size, epochs = 64, 40
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        0.004,
        epochs=epochs,
        steps_per_epoch=(len(y) + batch_size - 1) // batch_size,
        pct_start=0.12,
    )
    best = float("inf")
    pos_weight = torch.tensor([float((1 - y).sum() / y.sum())])
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(y)).split(batch_size):
            data = x[batch]
            if torch.rand(()) < 0.5:
                data = data.flip(3)
            jitter = (int(torch.randint(-2, 3, ())), int(torch.randint(-1, 2, ())))
            data = torch.roll(data, shifts=jitter, dims=(2, 3))
            loss = fn.binary_cross_entropy_with_logits(model(data)[:, 0], y[batch], pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat(
                [(model(q)[:, 0] + model(q.flip(3))[:, 0]) * 0.5 for q in v.split(batch_size)]
            )
            score = float(fn.binary_cross_entropy_with_logits(logits, vy))
        if score < best:
            best = score
            weights = copy.deepcopy(model.state_dict())
            print(epoch + 1, best, flush=True)
    model.load_state_dict(weights)
    args.out.mkdir(parents=True, exist_ok=True)
    export(model, v[:3].permute(0, 2, 3, 1) * 255, args.out / "steady.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/trajectory"))
    parser.add_argument("--out", type=Path, default=Path(".cache/trajectory-models"))
    train(parser.parse_args())
