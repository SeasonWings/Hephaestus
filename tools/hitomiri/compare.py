"""Re-render an exported chart in an isolated Windows player and compare the original camera frames.

Run from the source root with python -m tools.hitomiri.compare --help.
Only the video, the exported UGC, and its analysis.json are needed.
"""

import argparse
import json
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2

from hephaestus.media import picture, probe
from hephaestus.project import fingerprint
from hephaestus.rhythm import Timing

from .measure import FAMILIES, counts, direct, image_at, summarize


def frames(video, stride, origin, *, pixels):
    with av.open(str(video)) as clip:
        clip.streams.video[0].cctx.thread_count = 3
        for i, frame in enumerate(clip.decode(video=0)):
            if i % stride == 0 and frame.time is not None:
                yield float(frame.time - origin), picture(frame) if pixels else None


def prepare(project, output, stride=1, layers=False):
    meta = json.loads(project.read_text("utf8"))
    video = (project.parent / meta["source"]).resolve()
    if fingerprint(video) != meta["sha256"]:
        raise ValueError("The original recording differs from the exported project.")
    chart = project.with_name("chart.ugc").resolve()
    if not chart.is_file():
        raise FileNotFoundError(chart)
    speed = meta["metadata"].get("speed")
    if not speed or speed <= 0 or stride < 1:
        raise ValueError("Need a recognized note speed and a positive frame stride.")
    image_dir = output / "frames"
    if image_dir.exists():
        raise FileExistsError("Use a fresh capture directory.")
    image_dir.mkdir(parents=True)
    tm = Timing(**meta["timing"])
    origin = probe(video).origin
    timestamps = [t for t, _ in frames(video, stride, origin, pixels=False)]
    if not timestamps:
        raise ValueError("No decodable video timestamps")
    job = {
        "chart": str(chart),
        "output": str(image_dir.resolve()),
        "speed": speed,
        "seconds": [t - tm.origin - tm.lag for t in timestamps],
        "masks": layers,
    }
    info = {
        "video_sha256": meta["sha256"],
        "chart_sha256": fingerprint(chart),
        "source_version": meta["version"],
        "stride": stride,
        "source_origin": origin,
        "visual_zero": tm.origin + tm.lag,
        "samples": len(timestamps),
    }
    (output / "requests.json").write_text(json.dumps({"jobs": [job]}, ensure_ascii=False), "utf8")
    (output / "input.json").write_text(json.dumps(info, indent=2), "utf8")


def capture(player, output):
    player = player.resolve()
    profile = output.resolve() / "player-data"
    profile.mkdir(exist_ok=True)
    subprocess.run(
        [
            str(player),
            "-batchmode",
            "-force-d3d11",
            "-screen-fullscreen",
            "0",
            "-screen-width",
            "1280",
            "-screen-height",
            "720",
            "-logFile",
            str(output.resolve() / "player.log"),
            "-hitomiri-data-root",
            str(profile),
            "-transcription-jobs",
            str(output.resolve() / "requests.json"),
        ],
        cwd=player.parent,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=True,
    )


def evaluate(project, output, workers=3):
    meta = json.loads(project.read_text("utf8"))
    video = (project.parent / meta["source"]).resolve()
    folder = output / "frames"
    job = json.loads((output / "input.json").read_text("utf8"))
    shot = json.loads((folder / "capture.json").read_text("utf8"))
    if (
        fingerprint(video) != job["video_sha256"]
        or fingerprint(project.with_name("chart.ugc")) != job["chart_sha256"]
    ):
        raise ValueError("Source files changed after sampling.")
    if (
        shot["api"] != "Direct3D11"
        or shot.get("judgmentHz") != 60
        or not shot.get("songEffectClock")
        or shot["frames"] != job["samples"]
        or shot["firstFrame"] >= shot["lastFrame"]
        or shot["width"] != 1280
        or shot["height"] != 720
    ):
        raise ValueError("Mismatched Windows Player output")

    def compare(i, t, image):
        if abs(shot["seconds"][i] + job["visual_zero"] - t) > 0.00001:
            raise ValueError("Sample timestamp mismatch")
        raw = direct(image)
        game = direct(image_at(folder, i))
        values = {name: counts(raw[:, :, j], game[:, :, j]) for j, name in enumerate(FAMILIES)}
        return {"frame": i, "time": t, "counts": values}

    cv2.setNumThreads(1)
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        active = deque()
        for i, (t, image) in enumerate(frames(video, job["stride"], job["source_origin"], pixels=True)):
            active.append(pool.submit(compare, i, t, image))
            if len(active) >= 2 * workers:
                rows.append(active.popleft().result())
        rows.extend(item.result() for item in active)
    if len(rows) != job["samples"]:
        raise ValueError("Incomplete comparison")
    summary = summarize(rows)
    evidence = {
        **job,
        "engine": shot["engine"],
        "device": shot["device"],
        "api": shot["api"],
        "pipeline": shot["pipeline"],
        "judgment_hz": shot["judgmentHz"],
        "song_effect_clock": shot["songEffectClock"],
        "judgments": shot["judgments"],
        "judged": shot["judged"],
        "generated_crush_actions": shot["crushActions"],
        "frames": rows,
        "summary": summary,
    }
    (output / "comparison.json").write_text(json.dumps(evidence, ensure_ascii=False), "utf8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--player", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--layers", action="store_true")
    args = ap.parse_args()
    prepare(args.analysis, args.output, args.stride, args.layers)
    capture(args.player, args.output)
    print(json.dumps(evaluate(args.analysis, args.output), indent=2))


if __name__ == "__main__":
    main()
