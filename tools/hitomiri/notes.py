"""One-to-one checks on the quantized notes actually reported at UGC export."""

import argparse
import json
import math
from pathlib import Path

from hephaestus.air import Action
from hephaestus.edges import Marker
from hephaestus.paths import PathNote
from hephaestus.rhythm import Timing
from tools.evaluate import compare, summarize
from tools.labels import air_reference, reference


def exported_paths(report):
    clock = Timing(**report["timing"])

    def point(row, kind):
        return Marker(clock.time(row["tick"]), row["lane"], row["width"], kind, 1.0)

    anchors = []
    notes = []
    for event in report["events"]:
        kind = event["kind"]
        head = point(event, kind)
        children = []
        for i, row in enumerate(event["children"]):
            if row["control"]:
                role = "control"
            elif kind.endswith("hold"):
                role = "h_end"
            else:
                role = "s_end" if i == len(event["children"]) - 1 else "s_step"
            children.append(point(row, role))
        note = PathNote(head, kind, children, no_line=event.get("no_line", False))
        if event.get("air"):
            end = children[-1] if children else head
            end.air = event["air"]
            anchors.append(end)
            note.air_height = event.get("air_height", 80)
            note.air_path = [
                Action(clock.time(q["tick"]), q["lane"], q["width"], q["control"], q["height"])
                for q in event.get("air_path", [])
            ]
        notes.append(note)
    return anchors, notes


def measure_export(report, chart, offset):
    if not math.isfinite(offset):
        raise ValueError("Invalid global chart offset")
    anchors, notes = exported_paths(report)
    return compare(anchors, notes, reference(chart), offset, air_reference(chart))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis", type=Path)
    ap.add_argument("--chart", type=Path, required=True, help="Local reference C2S file")
    ap.add_argument("--offset", type=float, required=True, help="Video time corresponding to C2S zero")
    args = ap.parse_args()
    report = json.loads(args.analysis.read_text("utf8"))
    metrics = measure_export(report, args.chart, args.offset)
    print(json.dumps(summarize({"chart": {"metrics": metrics}}), indent=2))


if __name__ == "__main__":
    main()
