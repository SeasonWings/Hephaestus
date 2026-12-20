"""Compare a saved transcription and a reference UGC against one fixed camera schedule."""

import argparse
import json
import math
from pathlib import Path

import cv2

from hephaestus.media import probe
from hephaestus.project import fingerprint
from hephaestus.rhythm import Timing

from .compare import capture, frames
from .measure import measure


def comparison_jobs(project, reference, reference_zero, schedule, output):
    """Both jobs share the camera speed. Only their time origins can differ."""
    metadata = json.loads(project.read_text("utf8"))
    video = (project.parent / metadata["source"]).resolve()
    chart = project.with_name("chart.ugc").resolve()
    speed = metadata["metadata"]["speed"]
    if not speed or not math.isfinite(speed) or speed <= 0 or not math.isfinite(reference_zero):
        raise ValueError("Need a positive note speed and a finite reference offset.")
    if not schedule or not all(
        isinstance(q, list)
        and len(q) == 2
        and isinstance(q[1], str)
        and isinstance(q[0], (int, float))
        and math.isfinite(q[0])
        and q[0] >= 0
        and (i == 0 or q[0] > schedule[i - 1][0])
        for i, q in enumerate(schedule)
    ):
        raise ValueError("The schedule must contain increasing video timestamps and labels.")
    if fingerprint(video) != metadata["sha256"]:
        raise ValueError("Video differs from the exported project.")
    timing = Timing(**metadata["timing"])
    visual_zero = timing.origin + timing.lag
    jobs = []
    for name, path, offset in (
        ("candidate", chart, visual_zero),
        ("reference", reference.resolve(), reference_zero),
    ):
        jobs.append(
            {
                "chart": str(path),
                "output": str((output / name).resolve()),
                "speed": speed,
                "masks": True,
                "seconds": [t - offset for t, _ in schedule],
            }
        )
    info = {
        "chart_sha256": fingerprint(chart),
        "video_sha256": metadata["sha256"],
        "reference_sha256": fingerprint(reference),
        "reference_zero": reference_zero,
        "visual_zero": visual_zero,
        "speed": speed,
    }
    return video, jobs, info


def collect(video, schedule, destination):
    # Require the recorded PTS, so a different edit cannot be matched silently.
    destination.mkdir()
    i = 0
    for t, frame in frames(video, 1, probe(video).origin, pixels=True):
        if t < schedule[i][0] - 1e-5:
            continue
        if abs(t - schedule[i][0]) > 1e-5:
            raise ValueError(f"Video has no frame at {schedule[i][0]} seconds.")
        if not cv2.imwrite(str(destination / f"{i:05d}.png"), frame):
            raise OSError(f"Failed to store camera image {i}.")
        i += 1
        if i == len(schedule):
            break
    if i != len(schedule):
        raise ValueError("The video ended before the final scheduled sample.")
    (destination / "frames.json").write_text(json.dumps(schedule, ensure_ascii=False), "utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument(
        "--reference-zero", type=float, required=True, help="Video seconds at reference UGC time zero"
    )
    ap.add_argument(
        "--schedule", type=Path, required=True, help="JSON array of [PTS in seconds, sample stratum]"
    )
    ap.add_argument("--player", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    schedule = json.loads(args.schedule.read_text("utf8"))
    dest = args.output
    video, jobs, info = comparison_jobs(
        args.analysis, args.reference, args.reference_zero, schedule, dest
    )
    dest.mkdir(parents=True, exist_ok=False)
    collect(video, schedule, dest / "camera")
    (dest / "requests.json").write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), "utf8")
    capture(args.player, dest)
    report = measure(dest / "camera", dest / "candidate", dest / "reference")
    (dest / "comparison.json").write_text(
        json.dumps({**info, **report}, ensure_ascii=False, indent=2), "utf8"
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
