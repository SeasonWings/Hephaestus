import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import (
    __version__,
    accents,
    air,
    air_fans,
    air_landing,
    air_owners,
    airjoin,
    airpaths,
    airscroll,
    background_rails,
    cadence,
    cascades,
    chords,
    continuity,
    crossings,
    crush,
    crush_depth,
    crush_runs,
    decoration,
    drift,
    edge_sustains,
    elevation,
    gold_sweeps,
    handoffs,
    hud,
    lettering,
    media,
    mirrors,
    multiplicity,
    ornaments,
    outfield,
    overlaps,
    panels,
    profiles,
    pulses,
    rails,
    raised,
    rays,
    repeats,
    returns,
    ribbon,
    risers,
    silhouette,
    slow_sections,
    speed,
    steady,
    stops,
    strands,
    sweeps,
    tiers,
    ugc,
    underlay,
)
from . import layers as stacks
from .airview import CameraSamples, Views
from .edges import BASE_SECONDS, Marker, covered_down_arrows, detect
from .paths import reconstruct
from .projection import HZ, WIDTH, Field, FrameMotion, calibrate, scan
from .rhythm import Timing, estimate, regular_grid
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
        if high is not None:
            steady.classify(strip, high, markers, seconds / BASE_SECONDS, bars, views)
    return markers, bars


def assemble(
    strip,
    high,
    seconds,
    markers,
    views=None,
    bars=(),
    *,
    ribbons=None,
    ground_map=None,
    air_map=None,
    sample=None,
    timing=None,
    boxes=(),
):
    """The offline evaluation and desktop export share the exact same solver."""
    bpm = timing.bpm if timing else None
    outer, markers = outfield.partition(markers)
    # Apply height overrides after linking. Masking the edits during
    # reconstruction keeps the same automatic branches and node keys.
    edited = {}
    for i, m in enumerate(markers):
        if m.height_edits:
            markers[i] = replace(m, height_edits={})
            edited[id(markers[i])] = m
    if views is not None and ribbons is None:
        ribbons = ribbon.observe(strip)
    notes, orphan = reconstruct(strip, markers, views, ribbons, rank=views is not None)
    if views is not None and any(p.kind.endswith("slide") for p in notes):
        ribbon.refine(notes, ribbons)
        ribbon.straighten(strip, notes)
        ribbon.expand_pairs(strip, notes)
        ribbon.restore_loops(notes, ribbons, views)
        ribbon.bridge_crossings(strip, notes)
        if ground_map is None:
            ground_map = profiles.infer(strip)
        profiles.ground(ground_map, notes, strip, seconds / BASE_SECONDS)
        continuity.stitch(ground_map, markers, notes, orphan)
    for p in notes:
        anchor = p.points[-1] if p.points else p.head
        if anchor.air in ("S", "H") and anchor.air_curve:
            p.air_height = 80 if anchor.air == "H" else anchor.air_height or 0
            p.air_path = [
                air.Action(anchor.time + dt, x, width, control, z)
                for dt, x, width, z, control in anchor.air_curve
            ]
    unlinked = []
    if views is not None:
        airpaths.recover_anchors(notes, orphan, bars)
        airpaths.short_actions(notes, bars)
    if high is not None:
        actions = air.actions(high, seconds / BASE_SECONDS)
        if views is not None and air_map is None:
            air_map = profiles.infer(high, air=True)
        tracking = profiles.air_signal(high, air_map) if air_map is not None else None
        unlinked = air.link(high, notes, seconds / BASE_SECONDS, strip, bars=actions, tracking=tracking)
    if views is not None:
        airpaths.connect(views, notes, bars)
        airscroll.shared_tails(views, notes)
        if high is not None:
            rails.refine(views, high, notes)
            steady.refine(high, notes, steady.with_observations(actions, bars))
            profiles.airborne(air_map, notes, high, seconds / BASE_SECONDS)
            chords.shared(high, notes, actions, seconds / BASE_SECONDS)
            chords.nested(high, notes, actions, seconds / BASE_SECONDS)
            chords.continue_bars(high, notes, actions, bars, seconds / BASE_SECONDS)
            airjoin.pairs(high, notes, actions, seconds / BASE_SECONDS)
            airjoin.converge(high, notes, seconds / BASE_SECONDS)
            chords.elevated_crossings(views, notes)
            sweeps.restore(high, notes, actions, seconds / BASE_SECONDS, sample, bpm)
            airjoin.braid(high, notes, actions, seconds / BASE_SECONDS)
            airjoin.shared_grid(high, notes, boxes, seconds / BASE_SECONDS)
            airjoin.contact(high, notes, boxes, seconds / BASE_SECONDS)
            airjoin.crossing(notes, markers)
            strands.recover(high, notes, actions, bars, boxes, seconds / BASE_SECONDS)
            # Shared rows can disprove a local claim on a passing strand.
            airjoin.shared_arcs(high, notes, actions, seconds / BASE_SECONDS, sample)
            strands.under_caps(high, views, notes, orphan, actions, seconds / BASE_SECONDS, bpm)
            crossings.recover(strip, high, views, notes, markers, bars, timing, sample)
            returns.edge_landings(views, high, notes, seconds / BASE_SECONDS)
            returns.elevated_actions(views, notes, bars)
            returns.vertical_landings(views, notes)
            rails.alternating_climbs(views, notes)
            handoffs.paired(strip, high, views, notes, seconds / BASE_SECONDS)
            if timing is not None:
                tiers.high_tips(views, notes, timing)
            air_owners.resolve(notes, views, bars)
    if outer:
        outfield.rebuild(outer, notes, orphan)
    if views is not None:
        stacks.restore(strip, notes, views, markers, orphan, high=high, timing=timing)
        # Resolve multiplicity before giving a single-owner fallback its turn.
        if high is not None:
            air_landing.recover(views, notes, markers, bars)
            air_landing.paired_taps(views, notes, markers)
            airjoin.folding_arms(high, notes, boxes, seconds / BASE_SECONDS)
        actions = [q for p in notes for q in p.air_path if not q.control]

        def observed(bar):
            return any(
                abs(a.time - bar.time) < 0.02
                and (bar.lane, bar.width) == (a.lane, a.width)
                and (
                    not isinstance(bar, elevation.ElevatedBar) or abs(1 + a.height * 0.05 - bar.level) < 0.3
                )
                for a in actions
            )

        unlinked = [bar for bar in unlinked if bar.control or not observed(bar)]
        unlinked.extend(
            b for b in bars if b.confidence > 0.90 and abs(b.level - 5.0) > 0.25 and not observed(b)
        )
    if edited:
        # The editor and UGC report use the original marker identities.
        for p in notes:
            p.head = edited.get(id(p.head), p.head)
            p.points = [edited.get(id(q), q) for q in p.points]
        orphan = [edited.get(id(m), m) for m in orphan]
    # Edits apply to this path alone. Two AIRs may share an observation.
    for path in notes:
        m = path.points[-1] if path.points else path.head
        if m.height_edits and path.air_path and ugc.air_kind(path) == "S":
            path.air_height = m.height_edits.get("start", path.air_height)
            path.air_path = [replace(a, height=m.height_edits.get(a.key, a.height)) for a in path.air_path]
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
    ground_map: np.ndarray | None = None
    air_map: np.ndarray | None = None
    rail_windows: dict | None = None

    @property
    def crush_count(self):
        return len(self.crushes) + sum(r.steps + 1 for r in self.runs)

    def _sample_rail(self, start, end):
        # Cache only the requested seconds for later edits and preview.
        if self.rail_windows is None:
            self.rail_windows = {}
        low, high = int(start), math.ceil(end)
        if (low, high) not in self.rail_windows:
            _, _, band = outfield.unfold(self.file, self.source, self.field, low, high)
            self.rail_windows[low, high] = band[:, WIDTH : 2 * WIDTH].copy()
        return self.rail_windows[low, high], low

    def build(self):
        issues = []
        for change in self.scrolls:
            issues.append(
                {
                    "time": change.change,
                    "reason": (
                        "检测到局部停速和倒速，请复核回转时刻、键面和空中轨迹"
                        if change.travel and change.slow == 0
                        else "已按逐帧位移校正连续变速区间，请复核重叠条数和升空高度"
                        if change.travel
                        else f"根据画面位移估计局部滚速为 {change.slow:.3f} 倍，请核对变速区间和轨迹"
                    ),
                }
            )
        for tick, _, bpm in self.timing.changes():
            issues.append(
                {"time": self.timing.recording_time(tick), "reason": f"估计局部拍速切换到 {bpm:g} BPM，请复核"}
            )
        if self.metadata.get("realigned_frames"):
            issues.append(
                {
                    "time": self.metadata["realignment_start"],
                    "reason": f"已校正 {self.metadata['realigned_frames']} 帧周期性位移，请复核高速折返和音画同步",
                }
            )
        if self.timing.frame_shift:
            issues.append(
                {
                    "time": self.timing.frame_shift[0][0],
                    "reason": f"检测到 {len(self.timing.frame_shift)} 处画面时间偏移，已分段修正，请核对同步",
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
        if self.views is not None and self.ground_map is None:
            self.ground_map = profiles.infer(self.strip)
        if self.views is not None and self.air_strip is not None and self.air_map is None:
            self.air_map = profiles.infer(self.air_strip, air=True)
        notes, orphan, unlinked = assemble(
            self.strip,
            self.air_strip,
            self.field.seconds,
            self.markers,
            self.views,
            self.elevated_bars,
            ribbons=self.ribbons,
            ground_map=self.ground_map,
            air_map=self.air_map,
            sample=self._sample_rail,
            timing=self.timing,
            boxes=crush_depth.action_faces(self.crushes, self.runs),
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
        expanded = Counter(p.head.time for p in notes if p.head.exterior and (p.points or p.air_path))
        for path in notes:
            anchor = path.points[-1] if path.points else path.head
            if path.head.exterior and (path.points or path.air_path):
                count = expanded.pop(path.head.time, 0)
                if count:
                    issues.append(
                        {
                            "time": path.head.time,
                            "reason": f"扩展视野识别出 {count} 条轨迹，请在越界视图检查分支、宽度与起落点",
                        }
                    )
            elif path.head.recovered_controls is not None:
                issues.append(
                    {
                        "time": path.head.time,
                        "reason": "从连续彩带推测了 SLIDE，请检查起止点、宽度和中间键",
                    }
                )
            if (
                path.air_path
                and path.air_path[-1].control
                and 0 < path.air_path[-1].time - anchor.time < 0.015
                and (path.inferred_rail or anchor.air_curve)
            ):
                issues.append(
                    {"time": anchor.time, "reason": "极短 AIRSLIDE 的尾点为推测值，请检查起落高度和持续时间"}
                )
            elif (
                anchor.air == "H"
                and len(anchor.air_curve) == 1
                and anchor.air_curve[0][0] < 0.048
            ):
                issues.append(
                    {"time": anchor.time, "reason": "极短 AIRHOLD 的动作条紧邻起点，请核对类型和尾点"}
                )
            elif path.inferred_rail:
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
                not path.air_path or anchor.height_edits.keys() - {"start", *(a.key for a in path.air_path)}
            ):
                issues.append(
                    {"time": anchor.time, "reason": "高度修正所对应的 AIR 节点已变化，请重新检查"}
                )
            if len(anchor.air_curve) > 1 and not anchor.exterior:
                issues.append(
                    {
                        "time": anchor.time,
                        "reason": "根据多帧画面拟合了 AIR 轨迹，请核对起落位置、宽度与中途高度",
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
            if (
                (path.head.stream or path.shared_steps)
                and not path.head.exterior
                and path.kind.endswith("slide")
                and path.head.time != last_chord
            ):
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
            if path.same_frame or (path.points and path.points[-1].inferred_duration):
                if path.head.time - last_estimated > 1.5:
                    issues.append(
                        {
                            "time": path.head.time,
                            "reason": (
                                "起点和尾点出现在同一帧，短键时长及未显现的 AIR 末端需复核"
                                if path.head.exterior or path.same_frame
                                else "宽键下方有独立 AIR，本段极短 SLIDE 的持续时间为估计值"
                            ),
                        }
                    )
                last_estimated = path.head.time
            if path.stacked:
                issues.append(
                    {
                        "time": path.head.time,
                        "reason": "根据连续判定计数和画面轨迹推断了重叠层，请检查分支及归属",
                    }
                )
            if path.inferred_parent:
                issues.append(
                    {
                        "time": anchor.time,
                        "reason": "多条 AIR 轨迹从同一位置分开，已推测重合地面键，请核对",
                    }
                )
            if path.head.kind != path.kind:
                issues.append({"time": path.head.time, "reason": "未找到长条末端，首键按短键保留"})
            for m in [path.head, *path.points]:
                if m.kind == "control":
                    continue
                if m.air and path.points and m is not path.points[-1]:
                    issues.append({"time": m.time, "reason": "AIR 需要关联长条尾，起点或中途的 AIR 未写入"})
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
        warnings = [
            "草稿已按持续判定和键面时距估计局部 BPM，请复核变拍位置、滚速和装饰线。"
            if self.timing.tempo and self.timing.use_tempo
            else "草稿使用固定 BPM 和 4/4 拍。特殊变速和装饰线需复核。"
        ]
        if "@FLAG\tEXFIELD\tTRUE" in raw:
            warnings.append("已启用 EXFIELD 扩展列。请在越界视图核对轨道两侧的判定键和 AIR 轨迹。")
        elif any(m.exterior for m in self.markers):
            warnings.append("已保留扩展视野中的轨迹，判定键位于常规 16 列内。")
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
    motion = FrameMotion(field)
    shoulders = outfield.Probe(field, source.duration)
    camera = CameraSamples(field, source.duration, collect_crush=True, shoulders=shoulders)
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
        motion=motion,
    )
    if title_samples:
        stitched = hud.scrolling_title(title_samples)
        if stitched and stitched[0] and stitched[1] > 0.8:
            meta["title"], meta["title_score"] = stitched
            meta["title_stitched"] = True
    corrections = motion.cadence()
    if corrections:
        # The timestamp of the decoded frame stays unchanged. Only shift
        # its projected pixels, keeping video seek and audio playback intact.
        del layers
        meta["realigned_frames"] = len(corrections)
        meta["realignment_start"] = min(corrections)
        layers, _, _ = scan(
            path,
            source,
            field,
            lambda n, _: progress(0.78 + n * 0.01, "按实际帧间位移重新展开"),
            both=True,
            corrections=corrections,
        )
    strip, high = layers[:, :WIDTH], layers[:, WIDTH:]
    progress(0.79, "识别地面键与 AIR")
    views = camera.finish()
    if corrections and views:
        for timestamps in (views.times, views.boxes[:, 0]):
            timestamps[:] += np.array([corrections.get(t, 0) for t in timestamps]) / HZ
    ribbons = ribbon.observe(strip) if views is not None else None
    markers, bars = identify(strip, high, field.seconds, views, path, ribbons=ribbons)
    if not markers:
        raise ValueError("未定位到音符，请检查视频规格。")
    progress(0.86, "追踪地面和两侧装饰线")
    samples = sides.finish()
    traces = tuple(panels.enhance(samples, decoration.detect(strip, samples, field)))
    del sides, samples
    progress(0.9, "匹配 AIR-CRUSH 与空中装饰线")
    crushes = crush.detect(camera.crush_faces, field, markers, stacks=camera.stack_faces)
    traces += tuple(rays.detect(path, source, field, markers, crushes))
    traces += tuple(rays.raised(high, markers, bars, field))
    crushes, runs = crush_runs.detect(high, crushes)
    traces, scrolls = lettering.recover(path, source, strip, markers, views, traces)
    traces = tuple(traces) + tuple(ornaments.curtains(path, strip, field))
    traces += tuple(ornaments.ties(views, markers, crushes, runs))
    traces = list(traces)
    traces.extend(panels.floor_lines(path, source, field, strip, traces))
    traces = accents.recover(strip, high, markers, traces)
    ornaments.axial(high, markers, traces)
    traces.extend(risers.detect(path, source, field, strip, high, markers, crushes))
    traces.extend(risers.weaves(path, source, field, markers, bars, tuple(traces)))
    traces.extend(raised.verify(path, source, field, raised.recover(views, traces)))
    traces = tuple(traces)
    if views is not None:
        predicted = multiplicity.estimate(strip, markers)
        multiplicity.expand_chord(path, source, views, markers, predicted)
    scrolls = speed.rapid_scroll(path, source, field, strip, markers, views, scrolls)
    clock = airscroll.estimate(views, markers)
    progress(0.93, "拟合节拍并对齐音频")
    timing = estimate(strip, pcm, markers, bpm, downbeat, lag)
    if not corrections:
        timing.frame_shift = motion.shifts(source.duration, markers, timing)
    if motion.pulse_grid and bpm is None and downbeat is None and lag is None:
        fitted, phase = motion.pulse_grid
        timing = replace(
            timing, bpm=fitted, downbeat=timing.downbeat + phase, lag=timing.lag + phase, snap_window=0.0035
        )
    if views is not None:
        multiplicity.oscillations(strip, markers, views, predicted, timing)
        multiplicity.linear_fans(strip, markers, views)
        multiplicity.shared_bands(strip, markers, views, timing)
        overlaps.staggered(strip, markers)
        overlaps.flick_jumps(strip, markers, timing)
        overlaps.covered_sweeps(strip, markers, views, bars, timing)
        overlaps.wide_crossings(strip, markers, views, timing)
        overlaps.central_merge(strip, markers, views)
        background_rails.recover(strip, markers, views, timing)
        repeats.recover(strip, high, markers, bars, timing, field.seconds / BASE_SECONDS)
    windows = shoulders.windows()
    if windows:
        progress(0.94, "识别越界轨迹与两侧判定")
        if views is not None:
            views = views._replace(wide={})
        traces = outfield.recover(path, source, field, windows, markers, views, traces)
    if views is not None:
        steady.covered(strip, high, markers, bars, views)
        steady.capped_stems(high, markers, crushes, bars, field.seconds / BASE_SECONDS)
        crush_runs.trailing_rails(runs, markers)
        rails.climbing_forks(views, markers, timing.bpm)
    counts = hud.counters(tail)
    progress(0.95, "整理结果")
    result = Project(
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
    if views is not None:
        sweeps.rapid(
            high,
            markers,
            bars,
            field.seconds / BASE_SECONDS,
            result._sample_rail,
            timing,
            align=bpm is None and downbeat is None and lag is None,
        )
        covered_down_arrows(strip, high, markers, bars, field.seconds / BASE_SECONDS)
    if bpm is None and downbeat is None and lag is None:
        regular_grid(timing, markers)
    if views is not None:
        result.scrolls, result.crushes = cascades.recover(
            path, views, markers, timing, result.scrolls, result.crushes, camera.crush_faces
        )
        speed.accelerated_sweep(result)
        stops.recover(result, motion)
        drift.recover(result)
        slow_sections.recover(result, auto=bpm is None and downbeat is None and lag is None)
        repeats.patterned_crossings(strip, markers, views)
        multiplicity.edge_fans(strip, markers, views, bars)
        multiplicity.nested_starts(strip, markers, views, bars)
        mirrors.recover(strip, high, markers, timing)
        tiers.recover(result)
        handoffs.recover(views, strip, markers, bars, timing)
        tiers.short_arcs(views, strip, high, markers, bars)
        tiers.short_holds(markers, bars)
        tiers.floor_tips(views, markers, timing)
        air_fans.recover(views, strip, high, markers, timing)
        air_owners.remove_shadows(markers, bars)
        gold_sweeps.recover(views, strip, markers, bars, timing)
        edge_sustains.recover(views, strip, markers, timing)
        pulses.recover(views, strip, markers, bars, timing)
        crush_depth.recover(result, camera)
        crush_depth.connect_triplets(result)
    return result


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
                and 1 <= width <= 16
                and -16 <= lane < lane + width <= 32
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
