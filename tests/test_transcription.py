"""Fast synthetic checks. No game installation, footage or network required."""

import wave

import numpy as np

from hephaestus.air import Action
from hephaestus.edges import Marker, detect
from hephaestus.media import RATE, export_wav
from hephaestus.paths import PathNote, reconstruct
from hephaestus.rhythm import Timing, bar_grid
from hephaestus.ugc import serialize
from tools.evaluate import measure


def test_bar_grid_survives_missing_lines_and_bright_chords():
    times = 5.168 + np.arange(90) * 240 / 170
    observed = np.sort(np.r_[np.delete(times, [4, 13, 40]), times[::5] + 0.176])
    bpm, anchor, count, support = bar_grid(observed, np.ones_like(observed))
    assert bpm == 170 and count == 87 and support > 0.9
    assert abs(anchor - 5.168) < 0.001


def test_ex_before_simultaneous_keys_and_rounded_audio_start(tmp_path):
    timing = Timing(170, 5.168, 0.055, 92, 0.94, 0.5)
    items = [
        Marker(5.17, 10, 2, "ex", 1),
        Marker(5.215, 13, 2, "tap", 1),
        Marker(5.7, 2, 2, "tap", 1),
        Marker(5.7, 10, 2, "tap", 1),
    ]
    paths = [PathNote(m, m.kind, []) for m in items]
    raw, events = serialize(
        {"title": "テスト", "difficulty": "MASTER", "level": "12+"}, timing, paths, True, []
    )
    assert raw.startswith("@VER\t9\n") and "@CONST" not in raw
    assert raw.splitlines()[-4:] == ["#4'0:xQ2U", "#4'60:tT2", "#4'720:tI2", "#4'720:tQ2"]
    audio = np.zeros((6 * RATE, 2), np.float32)
    audio[round(5.113 * RATE)] = 1.2
    gain = export_wav(tmp_path / "audio.wav", audio, round(-timing.origin * RATE))
    with wave.open(str(tmp_path / "audio.wav"), "rb") as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2)
    assert gain < 1 and abs(np.argmax(pcm[:, 0]) - events[0]["tick"] * RATE / (170 * 8)) <= 1


def test_children_are_relative_to_parent_and_air_follows_tail():
    head = Marker(0.5, 0, 2, "exslide", 0.96)
    joint = Marker(0.75, 2, 2, "control", 0.0)
    end = Marker(1.0, 4, 2, "s_end", 0.9, "S", 0.9)
    path = PathNote(head, "exslide", [joint, end], True, [Action(1.5, 8, 2)])
    text, _ = serialize(
        {"title": "A\nB", "difficulty": "ULTIMA"}, Timing(120, 0, 0, 5, 1, 0), [path], False, []
    )
    assert text.splitlines()[-6:] == [
        "#0'480:xG2U",
        "#0'480:sG2Z",
        "#240>cI2",
        "#480>sK2",
        "#0'960:SK228N",
        "#480>sO228",
    ]
    assert "@BGM\t" not in text and "@TITLE\tA B" in text


def test_unpaired_hold_does_not_steal_next_hold_tail():
    flat = np.zeros((1800, 256, 3), np.uint8)
    flat[900:1201, 32:64, 2] = 185
    marks = [Marker(0.5, 2, 2, "hold", 1), Marker(1.5, 2, 2, "hold", 1), Marker(2.0, 2, 2, "h_end", 1)]
    paths, _ = reconstruct(flat, marks)
    assert [p.kind for p in paths] == ["tap", "hold"]
    assert paths[1].points == [marks[2]]
    assert not detect(np.zeros((600, 256, 3), np.uint8), 0.19)


def test_one_to_one_scoring_counts_duplicates_and_endpoint_errors():
    key = ("slide", 3, 2, 5, 2)
    result = measure(
        [(key, (1.0, 2.0)), (key, (3.0, 4.0))],
        [(key, (1.0, 2.0)), (key, (1.0, 2.0)), (key, (3.0, 4.022))],
    )
    assert (result["expected"], result["predicted"], result["matched"]) == (2, 3, 1)
