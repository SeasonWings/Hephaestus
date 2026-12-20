"""UMIGURI v9 export. A complete parent block is the unit of ordering."""

import json
import math
import re
import subprocess
from collections import defaultdict
from operator import index
from pathlib import Path

from .hud import DIFFICULTY

DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# The default PenguinTools C2S grid is 384 ticks per measure. An inferred
# attachment shorter than this can collapse onto its parent when converted.
C2S_UNIT = 1920 // 384
TYPES = {
    "tap": "t",
    "ex": "x",
    "hold": "h",
    "exhold": "h",
    "slide": "s",
    "exslide": "s",
    "flick": "f",
    "damage": "d",
}


def xy(m, *, extended=False):
    # Controls have the expanded coordinate range even without EXFIELD.
    left, right = (-16, 32) if extended or getattr(m, "kind", None) == "control" else (0, 16)
    if not (left <= m.lane and 1 <= m.width <= 16 and m.lane + m.width <= right):
        raise ValueError(f"{m.time:.3f} 秒的键超出可用列范围 [{left}, {right}) 或宽度无效。")
    return DIGITS[m.lane + 16] + DIGITS[m.width]


def text(s):
    return str(s).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def pos(tick):
    if tick < 0:
        raise ValueError("存在位于谱面零点以前的音符。")
    return f"{tick // 1920}'{tick % 1920}"


def encode_height(native):
    """HIPRECISION stores 20 * (display height - 1) in two Base36 digits."""
    hi, lo = divmod(index(native), 36)
    if not 0 <= hi < 36:
        raise ValueError("AIR 高度超出 UGC 两位 Base36 范围。")
    return DIGITS[hi] + DIGITS[lo]


def air_kind(path):
    end = path.points[-1] if path.points else path.head
    if path.air_path:
        moving = any((a.lane, a.width) != (end.lane, end.width) for a in path.air_path)
        elevated = path.air_height != 80 or any(a.height != 80 for a in path.air_path)
        return "S" if end.air == "S" or moving or elevated else "H"
    return "UC" if end.air in ("S", "H") else end.air


def _trace_rows(trace, timing):
    # ALD uses zero density for pure decoration. A control point always
    # uses the same absolute tick basis as the first point of this block.
    rows = []
    previous = -1
    last_height = 0
    for time, center, height in trace.points:
        tick = max(0, round(timing.tick(time) / C2S_UNIT) * C2S_UNIT)
        if tick <= previous:
            if abs(height - last_height) < 20:
                continue
            # Preserve a near-vertical ray at the shortest convertible interval.
            tick = previous + C2S_UNIT
        width = 2 - center % 2
        lane = (center - width) // 2
        point = DIGITS[lane + 16] + DIGITS[width] + encode_height(height)
        if not rows:
            start = tick
            rows.append(f"#{pos(tick)}:C{point}{trace.color}N,0")
        else:
            rows.append(f"#{tick - start}>c{point}")
        previous, last_height = tick, height
    return rows if len(rows) >= 2 else []


def _crush_rows(boxes, timing):
    seen = set()
    for box in boxes:
        tick = max(0, round(timing.tick(box.time) / C2S_UNIT) * C2S_UNIT)
        point = xy(box) + encode_height(box.height)
        if (tick, point) not in seen:
            # One visible action. A hidden connector shorter than the action
            # interval prevents the player from generating extra hits.
            yield f"#{pos(tick)}:C{point}ZN,1920"
            yield f"#{C2S_UNIT}>c{point}"
            seen.add((tick, point))


def _narrow_rails(timing, start, anchor, height, actions):
    """Keep the measured endpoints and the centers of all interior controls.

    In HITOMIRI an unheld AIR-SLIDE still lights its whole cover. An even
    width has an integer center, which a zero-width v9 control can express.
    Odd widths need one column. Neither control carries a new judgment.
    """
    if actions[-1]["tick"] - start < 0.12 * timing.bpm * 8:
        return actions

    def thin(point, tick=None):
        lane = point["lane"] + point["width"] // 2
        q = {**point, "lane": lane, "width": point["width"] % 2}
        if tick is not None:
            q.update(
                tick=tick, control=True, video_time=timing.recording_time(tick), render_only=True, node=None
            )
        return q

    prev = {"tick": start, "lane": anchor.lane, "width": anchor.width, "height": height, "control": False}
    result = []
    for i, point in enumerate(actions):
        keep = not point["control"] or i == len(actions) - 1
        if point["tick"] - prev["tick"] >= 4 * C2S_UNIT:
            if not prev["control"] and prev["width"] > 1:
                result.append(thin(prev, prev["tick"] + C2S_UNIT))
            if keep and point["width"] > 1:
                result.append(thin(point, point["tick"] - C2S_UNIT))
        result.append(point if keep else thin(point))
        prev = point
    return result


def serialize(
    metadata,
    timing,
    paths,
    audio,
    issues,
    markers=(),
    *,
    traces=(),
    arrow_clock=None,
    crushes=(),
    runs=(),
    narrow_rails=False,
    scrolls=(),
):
    bpm = timing.bpm
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM 必须为正数。")
    lines = [
        "@VER\t9",
        "@EXVER\t1",
        "@FLAG\tEXFIELD\tFALSE",
        "@FLAG\tEXLONG\tTRUE",
        "@FLAG\tHIPRECISION\tTRUE",
        "@FLAG\tSOFFSET\tFALSE",
        "@FLAG\tCLICK\tFALSE",
        "@FLAG\tBGMWCMP\tTRUE",
        "@FLAG\tDIFFTTL\tFALSE",
    ]
    for key, value in (
        ("TITLE", metadata["title"]),
        ("ARTIST", metadata.get("artist", "")),
        ("DIFF", DIFFICULTY.get(metadata["difficulty"])),
        ("LEVEL", metadata.get("level")),
        ("WEATTR", metadata.get("we_attribute") if metadata["difficulty"] == "WORLD'S END" else None),
        ("CONST", metadata.get("chart_constant") if metadata["difficulty"] != "WORLD'S END" else None),
    ):
        if value is not None and text(value):
            lines.append(f"@{key}\t{text(value)}")
    if metadata["title"].isascii():
        sort = re.sub(r"[^A-Z0-9]", "", metadata["title"].upper())
        if sort:
            lines.append(f"@SORT\t{sort}")
    if audio:
        lines.extend(["@BGM\taudio.wav", "@BGMOFS\t0"])
    lines.extend(
        [
            "@TICKS\t480",
            f"@MAINBPM\t{bpm:g}",
            "@MAINTIL\t0",
            "@BEAT\t0\t4\t4",
            f"@BPM\t0'0\t{bpm:g}",
            *(f"@BPM\t{pos(tick)}\t{tempo:g}" for tick, _, tempo in timing.changes()),
        ]
    )
    if arrow_clock is None:
        lines.extend(["@TIL\t0\t0'0\t1", "@USETIL\t0"])
    else:
        # The player samples AIR roll from MAINTIL. Keep every note on a
        # separate unit-rate timeline, including long paths and decorations.
        rate, shift = arrow_clock.scroll(timing)
        boundary = round(bpm * 8 / C2S_UNIT) * C2S_UNIT
        initial = rate + shift * bpm * 8 / boundary
        lines.extend(
            [
                f"@TIL\t0\t0'0\t{initial:.8f}",
                f"@TIL\t0\t{pos(boundary)}\t{rate:.8f}",
                "@TIL\t1\t0'0\t1",
                "@USETIL\t1",
            ]
        )
    normal = int(arrow_clock is not None)
    current = normal
    for group, change in enumerate(scrolls, 2):
        lines.append(f"@TIL\t{group}\t0'0\t1")
        last = 0
        for time, speed in change.knots(timing):
            tick = max(last + C2S_UNIT, round(timing.tick(time) / C2S_UNIT) * C2S_UNIT)
            lines.append(f"@TIL\t{group}\t{pos(tick)}\t{speed:.7f}")
            last = tick

    def select(group):
        nonlocal current
        if not isinstance(group, int) or (group and not 2 <= group < len(scrolls) + 2):
            raise ValueError("局部变速时间线编号无效。")
        next_group = group or normal
        if next_group != current:
            lines.append(f"@USETIL\t{next_group}")
            current = next_group

    records = []
    extended = False

    def span_code(m):
        nonlocal extended
        if m.kind != "control" and (m.lane < 0 or m.lane + m.width > 16):
            extended = True
        return xy(m, extended=extended)

    marker_ids = {id(m): i for i, m in enumerate(markers)}
    covers = {(m.time, m.lane, m.width): i for i, m in enumerate(markers) if m.kind in ("tap", "ex")}
    carriers = set()

    for path in paths:
        m, kind = path.head, path.kind

        def stamp(marker, measured=m.exterior):
            return timing.stamp(marker, measured=measured)

        select(m.timeline)
        tick = stamp(m)
        where = pos(tick)
        span = span_code(m)
        # PenguinTools consumes one bare EX overlay per cell. Repeating it for
        # a fork would turn the other overlays into extra playable short keys.
        if kind in ("exhold", "exslide") and (tick, span) not in carriers:
            lines.append(f"#{where}:x{span}U")
            carriers.add((tick, span))
        suffix = (
            "Z" if path.no_line else {"ex": "U", "flick": "A", "slide": "0", "exslide": "0"}.get(kind, "")
        )
        lines.append(f"#{where}:{TYPES[kind]}{span}{suffix}")
        data = {
            "kind": kind,
            "tick": tick,
            "lane": m.lane,
            "width": m.width,
            "video_time": m.time,
            "children": [],
            "no_line": path.no_line,
        }
        if path.stacked:
            data["stacked"] = True
        if path.inferred_parent:
            data["inferred_parent"] = True
        if path.inferred_arrow:
            data["inferred_arrow"] = True
        if m.timeline:
            data["timeline"] = m.timeline
        if path.shared_steps:
            data["shared_steps"] = True
        if m.recovered_controls is not None:
            data["recovered_slide"] = True
        if marker_ids:
            data["marker_ids"] = [
                marker_ids.get(id(q), -1) for q in (m, *path.points) if q.kind != "control"
            ]
            if path.points and path.points[-1].inferred_duration:
                data["marker_ids"][0] = covers.get((m.time, m.lane, m.width), -1)
        prev = tick
        for j, child in enumerate(path.points):
            t = stamp(child) if child.kind != "control" else round(timing.tick(child.time))
            if child.kind == "s_step" and j + 1 < len(path.points):
                after = path.points[j + 1]
                gap = after.time - child.time
                if after.kind in ("s_step", "s_end") and 0 < gap < 0.009:
                    # Two caps may bracket a near-instantaneous jump. Keep
                    # the departure on its beat and the measured separation.
                    t = stamp(after) - max(1, round(gap * bpm * 8))
            if path.same_frame:
                t = tick + C2S_UNIT
                data["inferred_duration"] = True
            elif child.inferred_duration:
                t = tick + max(C2S_UNIT, round((child.time - m.time) * bpm * 8))
                data["inferred_duration"] = True
            is_control = child.kind == "control"
            if is_control and (t <= prev or t >= stamp(path.points[j + 1])):
                continue
            if t <= prev:
                t = prev + 1
                issues.append({"time": child.time, "reason": "路径节点量化重合，已向后移 1 tick"})
            prev = t
            body = "s" if child.kind == "h_end" else ("c" if is_control else "s") + span_code(child)
            lines.append(f"#{t - tick}>{body}")
            data["children"].append(
                {"tick": t, "lane": child.lane, "width": child.width, "control": is_control}
            )
        end = path.points[-1] if path.points else m
        direction = air_kind(path)
        if path.air_path:
            # AIR-SLIDE can remain stationary. Preserve the classified family.
            moving = direction == "S"
            payload = (
                "S" + span_code(end) + encode_height(path.air_height) + "N"
                if moving
                else "H" + span_code(end) + "N"
            )
            lines.append(f"#{pos(prev)}:{payload}")
            data["air"] = direction
            data["air_height"] = path.air_height
            data["air_path"] = []
            last = prev
            for i, action in enumerate(path.air_path):
                # An AHX/ASC tail is a real, unjudged end, even without a later action.
                final = i == len(path.air_path) - 1
                q = stamp(action) if final or not action.control else round(timing.tick(action.time))
                if not i and final and 0 < action.time - end.time < 0.009:
                    q = prev + max(1, round((action.time - end.time) * bpm * 8))
                if not i and (end.inferred_duration or path.same_frame):
                    q = max(q, prev + C2S_UNIT)
                if action.control and not final and (not moving or q >= stamp(path.air_path[i + 1])):
                    continue
                if q <= last:
                    if action.control and not final:
                        continue
                    q = last + 1
                    issues.append({"time": action.time, "reason": "AIR 节点量化重合，已向后移 1 tick"})
                last = q
                data["air_path"].append(
                    {
                        "tick": q,
                        "video_time": action.time,
                        "node": action.key,
                        "lane": action.lane,
                        "width": action.width,
                        "control": action.control,
                        "height": action.height,
                    }
                )
            if moving and narrow_rails:
                data["air_path"] = _narrow_rails(timing, prev, end, path.air_height, data["air_path"])
            for point in data["air_path"]:
                node = "c" if point["control"] else "s"
                if moving:
                    lane, width = point["lane"], point["width"]
                    if not (
                        -16 <= lane
                        and lane + width <= 32
                        and 0 <= width <= 16
                        and (width or point["control"])
                    ):
                        raise ValueError("AIR 轨迹的列位或宽度无效。")
                    if not point["control"] and (lane < 0 or lane + width > 16):
                        extended = True
                    node += DIGITS[lane + 16] + DIGITS[width] + encode_height(point["height"])
                lines.append(f"#{point['tick'] - prev}>{node}")
        elif direction:
            if end.air in ("H", "S"):
                issues.append({"time": end.time, "reason": "长 AIR 只导出了起点，需要补持续线与动作"})
            lines.append(f"#{pos(prev)}:a{span_code(end)}{direction}N")
            data["air"] = direction
        records.append(data)
    # Plain UGC has no imported C2S role metadata. An ordinary EX at this
    # location can become a long-note effect on conversion back to C2S.
    overlays = defaultdict(list)
    for event in records:
        if event["kind"] == "ex":
            overlays[event["tick"]].append((event["lane"], event["lane"] + event["width"]))
    for event in records:
        if event["kind"] in ("slide", "hold") and any(
            left <= event["lane"] and event["lane"] + event["width"] <= right
            for left, right in overlays.get(event["tick"], ())
        ):
            event["ex_overlap"] = True
            issues.append(
                {
                    "time": event["video_time"],
                    "reason": "EX 覆盖普通长条，转回 C2S 时可能合并短键或改变长条键型",
                }
            )
    for trace in traces:
        select(trace.timeline)
        if any(x < 1 or x > 31 for _, x, _ in trace.points):
            extended = True
        lines.extend(_trace_rows(trace, timing))
    by_timeline = defaultdict(list)
    for box in crushes:
        by_timeline[box.timeline].append(box)
    for timeline, boxes in by_timeline.items():
        select(timeline)
        lines.extend(_crush_rows(boxes, timing))
    select(0)
    for run in runs:
        select(run.timeline)
        start = max(0, round(timing.tick(run.time) / C2S_UNIT) * C2S_UNIT)
        period = max(1, round((timing.tick(run.end) - start) / run.steps))
        end = DIGITS[run.end_lane + 16] + DIGITS[run.end_width]
        lines.extend(
            [
                f"#{pos(start)}:C{xy(run)}{encode_height(run.height)}0N,{period}",
                f"#{period * run.steps}>c{end}{encode_height(run.end_height)}",
            ]
        )
    select(0)
    if extended:
        lines[lines.index("@FLAG\tEXFIELD\tFALSE")] = "@FLAG\tEXFIELD\tTRUE"
    return "\n".join(lines) + "\n", records


def validate(file: Path, cli: Path):
    """Do not let a successful exit code hide broken pairing or missing media."""
    result = subprocess.run(
        [str(cli.resolve()), "chart", "inspect", str(file.resolve())],
        check=False,
        text=True,
        encoding="utf8",
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise ValueError("PenguinTools 无法读取谱面。" + result.stderr[-300:]) from e
    data = report.get("data") or {}
    diagnostics = report.get("diagnostics", [])
    keys = [d.get("message", {}).get("key", "") for d in diagnostics]
    ok = bool(
        result.returncode == 0
        and report.get("success")
        and data.get("notesParsed")
        and data.get("formatVersion") == 9
        and not any(d.get("severity") == "error" for d in diagnostics)
        and not any("invalid_audio" in k or "pairing_notes_incompatible" in k for k in keys)
    )
    return {
        "ok": ok,
        "format": data.get("formatVersion"),
        "title": data.get("chart", {}).get("title"),
        "messages": keys,
        "diagnostics": diagnostics,
    }
