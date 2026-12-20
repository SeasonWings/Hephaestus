"""Qt interaction on overlapping SLIDE steps. No video, sound or external window."""

from types import SimpleNamespace

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from hephaestus.edges import Marker
from hephaestus.rhythm import Timing
from hephaestus.studio import Studio
from hephaestus.views import Track


def test_clicks_cycle_through_coincident_steps_but_only_empty_space_creates_a_tap():
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    track = Track()
    track.resize(406, 600)
    track.set_layer(2)
    marks = [Marker(0.5, 4, 4, "s_step", 1.0, stream=i) for i in (1, 2)]
    track.project = SimpleNamespace(markers=marks, timing=Timing(120, 0, 0, 1, 1, 0), strip=None)
    track.time = 0.5
    events = []

    def select(index):
        track.selected = index
        events.append(index)

    track.select.connect(select)
    track.add.connect(lambda *_: events.append("tap"))
    track.show()
    app.processEvents()
    y, pitch = track.scene()
    p = QPoint(round(track.left + 6 * pitch), round(y))
    try:
        QTest.mouseClick(track, Qt.MouseButton.LeftButton, pos=p)
        QTest.mouseDClick(track, Qt.MouseButton.LeftButton, pos=p)
        assert events == [0, 1]
        QTest.mouseDClick(track, Qt.MouseButton.LeftButton, pos=p + QPoint(0, 50))
        assert events == [0, 1, "tap"]
    finally:
        track.close()


def test_shared_marker_can_navigate_to_second_origin(monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    window = Studio()
    markers = [
        Marker(0.1, 1, 2, "slide", 1),
        Marker(0.1, 13, 2, "slide", 1),
        Marker(0.3, 7, 2, "s_step", 1),
    ]
    window.project = window.track.project = SimpleNamespace(
        markers=markers, timing=Timing(120, 0, 0, 1, 1, 0)
    )
    events = [
        {
            "kind": "slide",
            "tick": 96,
            "lane": m.lane,
            "width": 2,
            "no_line": False,
            "children": [{"tick": 288, "lane": 7, "width": 2}],
            "marker_ids": [i, 2],
        }
        for i, m in enumerate(markers[:2])
    ]
    selected = []
    monkeypatch.setattr(window, "select", selected.append)
    try:
        window.track.set_paths([events[0], *events])
        window.track.selected = 2
        window.update_connections(2)
        window.origin_button.click()
        menu = app.activePopupWidget()
        assert isinstance(menu, QMenu)
        menu.setActiveAction(menu.actions()[1])
        QTest.keyClick(menu, Qt.Key.Key_Return)
        assert selected == [1]
    finally:
        window.close()
        app.processEvents()


def test_outer_lane_clicks_and_edits_use_the_same_coordinate_system():
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    track = Track()
    track.resize(532, 500)
    track.set_layer(3)
    track.project = SimpleNamespace(
        markers=[Marker(1, -12, 4, "ex", 1.0)], timing=Timing(120, 0, 0, 1, 1, 0), strip=None
    )
    track.time = 1
    events = []
    track.select.connect(lambda index: events.append(("select", index)))
    track.add.connect(lambda _, x: events.append(("add", x)))
    track.show()
    app.processEvents()
    y, pitch = track.scene()
    try:
        pos = QPoint(round(track.left - 10 * pitch), round(y))
        QTest.mouseClick(track, Qt.MouseButton.LeftButton, pos=pos)
        for x in (-15.5, 31.5):
            point = QPoint(round(track.left + x * pitch), round(y + 36))
            QTest.mouseDClick(track, Qt.MouseButton.LeftButton, pos=point)
        assert events == [("select", 0), ("add", -16), ("add", 31)]
    finally:
        track.close()


def test_editing_bpm_keeps_sub_tick_phase_and_manual_tempo_choice():
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    window = Studio()
    timing = Timing(123, 1.231456, 0.037125, 32, 0.78, 1, tempo=((1920, 125), (5760, 123)))
    window.bpm.setValue(timing.bpm)
    window.lag.setValue(timing.lag * 1000)
    window.beat.setValue(timing.downbeat)
    window.local_tempo.setChecked(True)
    window.project = SimpleNamespace(timing=timing)
    before = timing.tick(5)
    try:
        window.bpm.setValue(120)
        assert timing.bpm == 120 and not timing.use_tempo and timing.tempo[-1] == (5760, 120)
        window.bpm.setValue(123)
        window.local_tempo.setChecked(True)
        assert timing.tick(5) == before and timing.use_tempo
        window.lag.setValue(1.25)
        assert timing.lag == 0.00125 and timing.downbeat == 1.231456
    finally:
        window.dirty = False
        window.close()
        app.processEvents()
