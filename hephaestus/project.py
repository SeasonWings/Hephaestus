import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import (
    __version__,
    air,
    airpaths,
    airscroll,
    cadence,
    crush,
    crush_runs,
    decoration,
    elevation,
    hud,
    lettering,
    media,
    rails,
    rays,
    returns,
    ribbon,
    silhouette,
    ugc,
    underlay,
)
from .airview import CameraSamples, Views
from .edges import BASE_SECONDS, Marker, detect
from .paths import reconstruct
from .projection import WIDTH, Field, calibrate, scan
from .rhythm import Timing, estimate
from .steps import (
    emerging,
    paired_flick_runs,
    paired_layers,
    recover_chords,
    recover_forks,
    recover_repeats,
    shared_loops,
    synchronous_runs,
)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_timing(bpm, downbeat, lag):
    if bpm is not None and (not math.isfinite(bpm) or not 10 <= bpm <= 1000):
        raise ValueError("BPM 需在 10 到 1000 之间。")
    if downbeat is not None and (not math.isfinite(downbeat) or downbeat < 0):
        raise ValueError("首拍时刻应为非负秒数。")
    if lag is not None and (not math.isfinite(lag) or abs(lag) > 2):
        raise ValueError("音画偏移需在 ±2000 毫秒内。")


def identify(strip, high, seconds, views=None, video=None, *, ribbons=None):
    markers = detect(strip, seconds, high)
    paired_layers(strip, markers)
    paired_flick_runs(strip, markers)
    shared_loops(strip, markers)
    synchronous_runs(strip, markers)
    cadence.separate(strip, markers, views, video, high, seconds / BASE_SECONDS)
    markers.extend(emerging(strip, markers))
    recover_chords(strip, high, seconds / BASE_SECONDS, markers)
    recover_repeats(strip, markers)
    recover_forks(strip, markers)
    bars = elevation.observe(views)
    if views is not None:
        elevation.estimate_stems(views, markers, bars)
        airpaths.hidden_holds(strip, markers, bars)
        airpaths.rapid_markers(markers, bars)
        airpaths.repeated_rows(strip, markers, bars)
        airpaths.vertical_caps(strip, markers, bars)
        airpaths.parallel_rails(views, markers, bars)
        airpaths.rising_fans(views, markers)
        returns.landings(views, markers)
        returns.recover(views, markers, bars)
        airpaths.tight(markers, bars)
        airpaths.angled(views, markers, bars)
        underlay.recover(strip, high, markers, views)
        cadence.restore_starts(strip, markers, views, video)
        airscroll.recover(views, markers)
        ribbon.fans(strip, markers, views)
        markers.sort(key=lambda m: (m.time, m.lane))
        if ribbons is None:
            ribbons = ribbon.observe(strip)
        ground, _ = reconstruct(strip, markers, views, ribbons)
        silhouette.recover(markers, ground, views, ribbons)
    return markers, bars


def assemble(strip, high, seconds, markers, views=None, bars=(), *, ribbons=None):
    """The offline evaluation and desktop export share the exact same solver."""
    if views is not None and ribbons is None:
        ribbons = ribbon.observe(strip)
    notes, orphan = reconstruct(strip, markers, views, ribbons)
    if views is not None and any(p.kind.endswith("slide") for p in notes):
        ribbon.refine(notes, ribbons)
        ribbon.straighten(strip, notes)
        ribbon.expand_pairs(strip, notes)
        ribbon.restore_loops(notes, ribbons, views)
        ribbon.bridge_crossings(strip, notes)
    for p in notes:
        anchor = p.points[-1] if p.points else p.head
        if anchor.air == "S" and anchor.air_curve:
            p.air_height = anchor.air_height or 0
            p.air_path = [
                air.Action(anchor.time + dt, x, width, control, z)
                for dt, x, width, z, control in anchor.air_curve
            ]
    unlinked = []
    if views is not None:
        airpaths.recover_anchors(notes, orphan, bars)
        airpaths.short_actions(notes, bars)
    if high is not None:
        unlinked = air.link(high, notes, seconds / BASE_SECONDS, strip)
    if views is not None:
        airpaths.connect(views, notes, bars)
        airscroll.shared_tails(views, notes)
        if high is not None:
            rails.refine(views, high, notes)
        actions = [q for p in notes for q in p.air_path if not q.control]

        def observed(bar):
            return any(
                abs(a.time - bar.time) < 0.02
                and (bar.lane, bar.width) == (a.lane, a.width)
                and (
                    not isinstance(bar, elevation.ElevatedBar)
                    or abs(1 + a.height * 0.05 - bar.level) < 0.3
                )
                for a in actions
            )

        unlinked = [bar for bar in unlinked if bar.control or not observed(bar)]
        unlinked.extend(
            b for b in bars if b.confidence > 0.90 and abs(b.level - 5.0) > 0.25 and not observed(b)
        )
    # Edits apply to this path alone. Two AIRs may share an observation.
    for path in notes:
        m = path.points[-1] if path.points else path.head
        if m.air == "S" and m.height_edits and path.air_path:
            path.air_height = m.height_edits.get("start", path.air_height)
            path.air_path = [
                replace(a, height=m.height_edits.get(a.key, a.height)) for a in path.air_path
            ]
    return notes, orphan, unlinked


@dataclass
class Project:
    file: Path
    sha256: str
    source: media.Recording
    metadata: dict
    field: Field
    timing: Timing
    markers: list[Marker]
    counts: dict
    gaps: list
    strip: np.ndarray
    pcm: np.ndarray | None
    air_strip: np.ndarray | None = None
    directory: Path | None = None
    views: Views | None = None
    elevated_bars: tuple = ()
    traces: tuple[decoration.Trace, ...] = ()
    arrow_clock: airscroll.ArrowClock | None = None
    include_traces: bool = True
    sync_arrows: bool = False
    narrow_rails: bool = False
    crushes: tuple[crush.Box, ...] = ()
    runs: tuple[crush_runs.Run, ...] = ()
    include_crush: bool = True
    scrolls: tuple[lettering.Scroll, ...] = ()
    ribbons: np.ndarray | None = None

    @property
    def crush_count(self):
        return len(self.crushes) + sum(r.steps + 1 for r in self.runs)

    def build(self):
        issues = []
        for change in self.scrolls:
            issues.append(
                {
                    "time": change.change,
                    "reason": f"从图案位移推测了局部滚速 {change.slow:.3f} 倍，请核对装饰线和升空轨迹",
                }
            )
        previous_crush = -math.inf
        for run in self.runs:
            issues.append(
                {
                    "time": run.time,
                    "reason": f"检测到连续 AIR-CRUSH，共 {run.steps + 1} 个动作，请核对连接线和间隔",
                }
            )
        for box in self.crushes:
            if box.time - previous_crush > 0.35:
                issues.append(
                    {"time": box.time, "reason": "从紫色判定块推测了 AIR-CRUSH，请核对层数、高度和间隔"}
                )
            previous_crush = box.time
        if self.views is not None and self.ribbons is None:
            self.ribbons = ribbon.observe(self.strip)
        notes, orphan, unlinked = assemble(
            self.strip,
            self.air_strip,
            self.field.seconds,
            self.markers,
            self.views,
            self.elevated_bars,
            ribbons=self.ribbons,
        )
        for bar in unlinked:
            hint = (
                f"（高度 {bar.level:g}，左列 {bar.lane}，宽度 {bar.width}）"
                if isinstance(bar, elevation.ElevatedBar)
                else ""
            )
            issues.append({"time": bar.time, "reason": "空中动作缺少连续线或可配对起点" + hint})
        for m in orphan:
            issues.append({"time": m.time, "reason": "未匹配的长条节点，未导出"})
        last_estimated = -math.inf
        last_chord = None
        for path in notes:
            anchor = path.points[-1] if path.points else path.head
            if path.head.recovered_controls is not None:
                issues.append(
                    {
                        "time": path.head.time,
                        "reason": "从连续彩带推测了 SLIDE，请检查起止点、宽度和中间键",
                    }
                )
            if path.inferred_rail:
                issues.append(
                    {
                        "time": anchor.time,
                        "reason": "根据绿色轨迹估计了无判定 AIR 末端，请核对高度和收尾时间",
                    }
                )
            if path.inferred_arrow:
                issues.append(
                    {"time": anchor.time, "reason": "两条 SLIDE 汇合处检测到左右双 AIR，请核对方向"}
                )
            if anchor.height_edits and (
                not path.air_path
                or anchor.height_edits.keys() - {"start", *(a.key for a in path.air_path)}
            ):
                issues.append(
                    {"time": anchor.time, "reason": "高度修正所对应的 AIR 节点已变化，请重新检查"}
                )
            if len(anchor.air_curve) > 1:
                issues.append(
                    {
                        "time": anchor.time,
                        "reason": "根据多帧画面拟合了 AIR 升降，请核对起落位置与中途高度",
                    }
                )
            elif any(a.height == 0 for a in path.air_path):
                issues.append(
                    {"time": path.air_path[-1].time, "reason": "AIR 动作落到地面，途中高度变化需要复核"}
                )
            if path.head.hold_stack and not path.head.timeline:
                issues.append(
                    {
                        "time": path.head.time,
                        "reason": "从底色和横向边缘补全了重叠 HOLD，请检查层数和尾点",
                    }
                )
            if (path.head.stream or path.shared_steps) and path.head.time != last_chord:
                issues.append(
                    {
                        "time": path.head.time,
                        "reason": "密集 SLIDE 反复重合，已按相邻轨迹分配中间键，请核对",
                    }
                )
                last_chord = path.head.time
            if path.points and path.points[-1].kind == "s_step":
                issues.append(
                    {
                        "time": path.points[-1].time,
                        "reason": "SLIDE 尾点被遮挡，暂以最后一个可见中间键收尾",
                    }
                )
            if path.points and path.points[-1].inferred_duration:
                if path.head.time - last_estimated > 1.5:
                    issues.append(
                        {
                            "time": path.head.time,
                            "reason": "宽键下方有独立 AIR，本段极短 SLIDE 的持续时间为估计值",
                        }
                    )
                last_estimated = path.head.time
            if path.inferred_parent:
                issues.append(
                    {
                        "time": path.points[-1].time,
                        "reason": "多条 AIR 轨迹从同一尾点分开，已推测重合地面长键，请核对",
                    }
                )
            if path.head.kind != path.kind:
                issues.append({"time": path.head.time, "reason": "未找到长条末端，首键按短键保留"})
            for m in [path.head, *path.points]:
                if m.kind == "control":
                    continue
                if m.air and path.points and m is not path.points[-1]:
                    issues.append(
                        {"time": m.time, "reason": "AIR 需要关联长条尾，起点或中途的 AIR 未写入"}
                    )
                if m.confidence < 0.76:
                    issues.append({"time": m.time, "reason": "键型或列宽置信度偏低"})
                if 0 < m.air_confidence < 0.65:
                    issues.append({"time": m.time, "reason": "AIR 类型或方向不确定"})
        issues.extend(
            {"time": a, "reason": f"画面时间戳间隔 {(b - a) * 1000:.0f} ms"} for a, b in self.gaps
        )
        return notes, issues

    def export(self, to: Path, validator=None):
        to = to.resolve()
        if to.exists() and any(to.iterdir()):
            raise FileExistsError(f"请选空目录，已有内容将保留。{to}")
        validate_timing(self.timing.bpm, self.timing.downbeat, self.timing.lag)
        notes, issues = self.build()
        if not notes:
            raise ValueError("没有可导出的地面键。")
        raw, events = ugc.serialize(
            self.metadata,
            self.timing,
            notes,
            self.pcm is not None,
            issues,
            self.markers,
            traces=self.traces if self.include_traces else (),
            arrow_clock=self.arrow_clock if self.sync_arrows else None,
            crushes=self.crushes if self.include_crush else (),
            runs=self.runs if self.include_crush else (),
            narrow_rails=self.narrow_rails,
            scrolls=self.scrolls,
        )
        warnings = ["草稿按固定 BPM、4/4 和 16 列写出。特殊变速、装饰线及扩展列需复核。"]
        if self.sync_arrows and self.arrow_clock:
            warnings.append(
                "已同步 HITOMIRI 上箭头动画。主时间线用于动画，普通音符使用独立的正常速度时间线。"
            )
        if self.include_crush and self.crush_count:
            warnings.append(
                "AIR-CRUSH 优先拟合有连续线的等间隔动作，其余按可见判定块导出。密度和遮挡处需要复核。"
            )
        if self.narrow_rails:
            warnings.append(
                "已用无判定控制点收窄 HITOMIRI 的 AIR-SLIDE 亮带。保留判定位置、宽度、时间和高度。"
            )
        if not self.metadata.get("chart_constant") and self.metadata["difficulty"] != "WORLD'S END":
            warnings.append("只读取了显示等级，未推测谱面定数。")
        if self.metadata.get("mirror") != "OFF":
            warnings.append("镜像开启或未知，按画面中的方向输出。")
        if self.timing.fit_ratio < 0.76:
            warnings.append("小节线与固定拍格吻合度低，可能存在变拍或特殊滚速。")
        if self.timing.audio_strength < 0.1:
            warnings.append("音频节拍较弱，建议试听并检查音画偏移。")
        if self.pcm is None:
            warnings.append("没有音轨，已省略 BGM 引用。")
        if not self.field.tracks or self.field.fit_px < 0:
            warnings.append("部分标定采用默认值，请核对轨道和列宽。")
        if len(set(self.metadata["title_samples"])) > 2:
            warnings.append("曲名可能滚动，需复核 OCR。")
        if not all(self.metadata.get(x) for x in ["difficulty", "level", "title"]):
            warnings.append("曲目信息不完整。")
        to.mkdir(parents=True, exist_ok=True)
        gain = 1.0
        pad = round(-self.timing.origin * media.RATE)
        if self.pcm is not None:
            gain = media.export_wav(to / "audio.wav", self.pcm, pad)
        target = to / "chart.ugc"
        target.write_text(raw, encoding="utf8", newline="\n")
        verification = ugc.validate(target, Path(validator)) if validator else None
        if verification and not verification["ok"]:
            warnings.append("PenguinTools 校验未通过，请查看诊断。")
        # A lossless strip is the compact review cache; no video frames or ML need replaying.
        cache = np.hstack((self.strip, self.air_strip)) if self.air_strip is not None else self.strip
        ok, encoded = cv2.imencode(".png", cache, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise ValueError("无法保存轨道缓存。")
        encoded.tofile(to / "track.png")
        if self.views is not None:
            self.views.save(to / "motion.npz")
        try:
            ref = os.path.relpath(self.file, to)
        except ValueError:
            ref = str(self.file)
        report = {
            "version": __version__,
            "status": "review",
            "source": ref,
            "sha256": self.sha256,
            "media": asdict(self.source),
            "metadata": self.metadata,
            "field": asdict(self.field),
            "timing": asdict(self.timing),
            "pcm_padding_frames": pad,
            "pcm_gain": float(gain),
            "counters": self.counts,
            "gaps": self.gaps,
            "markers": [asdict(m) for m in self.markers],
            "motion": self.views is not None,
            "air_observations": [a._asdict() for a in self.elevated_bars],
            "traces": [asdict(trace) for trace in self.traces],
            "include_traces": self.include_traces,
            "crushes": [asdict(box) for box in self.crushes],
            "crush_runs": [asdict(run) for run in self.runs],
            "include_crush": self.include_crush,
            "scrolls": [asdict(q) for q in self.scrolls],
            "arrow_clock": asdict(self.arrow_clock) if self.arrow_clock else None,
            "sync_arrows": self.sync_arrows,
            "narrow_rails": self.narrow_rails,
            "events": events,
            "warnings": warnings,
            "issues": sorted(issues, key=lambda i: i["time"]),
            "validation": verification,
        }
        (to / "analysis.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
        )
        self.directory = to
        return report


def new_directory(parent, video):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(parent) / f"{video.stem}-{stamp}"
    n = 1
    while path.exists():
        n += 1
        path = Path(parent) / f"{video.stem}-{stamp}-{n}"
    return path


def analyze(path, progress=lambda *_: None, bpm=None, downbeat=None, lag=None):
    path = Path(path).resolve()
    validate_timing(bpm, downbeat, lag)
    if path.name == "analysis.json":
        return reopen(path, progress)
    progress(0.01, "读取音视频")
    source = media.probe(path)
    digest = fingerprint(path)
    progress(0.04, "识别曲目信息")
    meta = hud.metadata(path, source)
    progress(0.1, "标定轨道")
    field = calibrate(path, source, meta["speed"])
    pcm = media.audio_pcm(path, source)
    title_samples = [] if len(set(meta["title_samples"])) > 2 else None
    camera = CameraSamples(field, source.duration, collect_crush=True)
    sides = decoration.SidePlanes(field, source.duration)
    layers, tail, gaps = scan(
        path,
        source,
        field,
        lambda n, msg: progress(0.15 + 0.63 * n, msg),
        both=True,
        title_samples=title_samples,
        camera=camera,
        sides=sides,
    )
    if title_samples:
        stitched = hud.scrolling_title(title_samples)
        if stitched and stitched[0] and stitched[1] > 0.8:
            meta["title"], meta["title_score"] = stitched
            meta["title_stitched"] = True
    strip, high = layers[:, :WIDTH], layers[:, WIDTH:]
    progress(0.79, "识别地面键与 AIR")
    views = camera.finish()
    ribbons = ribbon.observe(strip) if views is not None else None
    markers, bars = identify(strip, high, field.seconds, views, path, ribbons=ribbons)
    if not markers:
        raise ValueError("未定位到音符，请检查视频规格。")
    progress(0.86, "追踪地面和两侧装饰线")
    traces = tuple(decoration.detect(strip, sides.finish(), field))
    del sides
    progress(0.9, "匹配 AIR-CRUSH 与空中装饰线")
    crushes = crush.detect(camera.crush_faces, field, markers, stacks=camera.stack_faces)
    traces += tuple(rays.detect(path, source, field, markers, crushes))
    traces += tuple(rays.raised(high, markers, bars, field))
    crushes, runs = crush_runs.detect(high, crushes)
    traces, scrolls = lettering.recover(path, source, strip, markers, views, traces)
    clock = airscroll.estimate(views, markers)
    progress(0.93, "拟合节拍并对齐音频")
    timing = estimate(strip, pcm, markers, bpm, downbeat, lag)
    counts = hud.counters(tail)
    progress(0.95, "整理结果")
    return Project(
        path,
        digest,
        source,
        meta,
        field,
        timing,
        markers,
        counts,
        gaps,
        strip,
        pcm,
        high,
        views=views,
        elevated_bars=tuple(bars),
        traces=traces,
        crushes=crushes,
        runs=runs,
        scrolls=scrolls,
        ribbons=ribbons,
        arrow_clock=clock,
    )


def _saved_marker(row):
    marker = Marker(**row)
    if marker.recovered_controls is not None:
        previous = 0
        for dt, lane, width in marker.recovered_controls:
            if not (
                math.isfinite(dt)
                and dt > previous
                and isinstance(lane, int)
                and isinstance(width, int)
                and 0 <= lane < lane + width <= 16
            ):
                raise ValueError("工程中的 SLIDE 恢复轨迹无效。")
            previous = dt
        marker.recovered_controls = tuple(tuple(q) for q in marker.recovered_controls)
    return marker


def reopen(path, progress):
    data = json.loads(path.read_text("utf8"))
    video = (path.parent / data["source"]).resolve()
    if not video.exists() or fingerprint(video) != data["sha256"]:
        raise ValueError("原视频缺失或已变更，无法复用工程。")
    progress(0.25, "载入轨道缓存")
    strip = cv2.imdecode(np.fromfile(path.with_name("track.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    if strip is None or strip.shape[1] not in (WIDTH, WIDTH * 2):
        raise ValueError("缺少有效的 track.png 轨道缓存。")
    src = media.probe(video)
    pcm = media.audio_pcm(video, src)
    field = Field(**data["field"])
    views = Views.load(path.with_name("motion.npz"), field) if data.get("motion") else None
    return Project(
        video,
        data["sha256"],
        src,
        data["metadata"],
        field,
        Timing(**data["timing"]),
        [_saved_marker(v) for v in data["markers"]],
        data["counters"],
        data["gaps"],
        strip[:, :WIDTH],
        pcm,
        strip[:, WIDTH:] if strip.shape[1] > WIDTH else None,
        path.parent,
        views,
        tuple(elevation.ElevatedBar(**a) for a in data.get("air_observations", [])),
        traces=tuple(decoration.Trace(**trace) for trace in data.get("traces", [])),
        arrow_clock=airscroll.ArrowClock(**data["arrow_clock"]) if data.get("arrow_clock") else None,
        include_traces=data.get("include_traces", True),
        crushes=tuple(crush.Box(**box) for box in data.get("crushes", [])),
        runs=tuple(crush_runs.Run(**run) for run in data.get("crush_runs", [])),
        include_crush=data.get("include_crush", True),
        scrolls=tuple(lettering.Scroll(**q) for q in data.get("scrolls", [])),
        sync_arrows=data.get("sync_arrows", False),
        narrow_rails=data.get("narrow_rails", False),
    )
