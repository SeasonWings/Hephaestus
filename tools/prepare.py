"""Build rectified chart strips only for approved local reference pairs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import av
import cv2
import numpy as np

from hephaestus.airview import CameraSamples
from hephaestus.media import picture, probe
from hephaestus.projection import WIDTH, Field, calibrate, scan

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/strips"
EXTRA_FOLDERS = ("supplement", "motion", "pcheck", "alt")


def prepare(item):
    vid, record, depth = item
    base = CACHE / vid
    prepared = (
        all(base.with_suffix(ext).is_file() for ext in (".npy", ".air.npy", ".json"))
        and json.loads(base.with_suffix(".json").read_text("utf8"))["recording"]["sha256"]
        == record["sha256"]
    )
    if prepared:
        if not depth:
            return vid + " cached"
        camera_file = base.with_suffix(".views.npz")
        if camera_file.is_file():
            with np.load(camera_file, allow_pickle=False) as existing:
                if "digits" in existing:
                    return vid + " cached"
    cv2.setNumThreads(1)
    folder = record["split"] if record["split"] in EXTRA_FOLDERS else "videos"
    path = ROOT / "data" / folder / record["file"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Changed recording: {path.name}")
    source = probe(path)
    if prepared:
        geometry = Field(**json.loads(base.with_suffix(".json").read_text("utf8"))["field"])
    else:
        geometry = calibrate(path, source, record["speed"])
    camera = CameraSamples(geometry, source.duration) if depth else None
    if prepared:
        with av.open(str(path)) as f:
            f.streams.video[0].cctx.thread_count = 4
            for frame in f.decode(video=0):
                camera.add(frame.time - source.origin, picture(frame))
    else:
        strip, _, gaps = scan(path, source, geometry, both=True, camera=camera)
    if camera is not None:
        views = camera.finish()
        if views is None:
            raise ValueError(f"Empty recording: {vid}")
        target = base.with_suffix(".views.npz")
        views.save(target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
    if prepared:
        return record["ref"] + " " + vid + " camera"
    for name, pixels in ((".npy", strip[:, :WIDTH]), (".air.npy", strip[:, WIDTH:])):
        target = base.with_suffix(name)
        with target.with_suffix(".tmp").open("wb") as f:
            np.save(f, pixels)
        target.with_suffix(".tmp").replace(target)
    base.with_suffix(".json").write_text(
        json.dumps({"field": asdict(geometry), "recording": record, "gaps": gaps}, indent=2), "utf8"
    )
    return f"{record['ref']} {vid} {geometry.seconds:.5f} s  gaps={len(gaps)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--depth", action="store_true", help="Cache multi-view AIR observations")
    parser.add_argument(
        "--split",
        choices=["train_candidate", "holdout", *EXTRA_FOLDERS],
        default="train_candidate",
    )
    parser.add_argument("--ref", nargs="+")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    folder = args.split if args.split in EXTRA_FOLDERS else "videos"
    pairs = json.loads((ROOT / "data" / folder / "index.json").read_text("utf8"))
    items = [
        (v, r, args.depth)
        for v, r in pairs.items()
        if r["status"] == "ok" and r["split"] == args.split and (not args.ref or r["ref"] in args.ref)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(prepare, items):
            print(result, flush=True)
