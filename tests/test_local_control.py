# SPDX-License-Identifier: GPL-3.0-or-later
"""Starting and stopping runs from a script (--local-control)."""

import sys
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from gui_v2 import local_control as lc


class Coordinator(QObject):
    def __init__(self):
        super().__init__()
        self.calls, self.running, self.counting = [], False, False
        self._controller = SimpleNamespace(is_running=lambda: self.running)
        self._countdown_timer = SimpleNamespace(isActive=lambda: self.counting)
        self._schemacraft = SimpleNamespace(
            _runs=SimpleNamespace(setValue=lambda n: self.calls.append(("runs", n))))

    def _start_schemacraft(self):
        pass

    def _arm_button_start(self, _start, _page, kind):
        self.calls.append(("armed", kind))
        self.counting = True

    def _on_countdown_tick(self):
        assert self._countdown_remaining == 0
        self.counting = False
        self.calls.append(("start",))

    def _stop(self):
        self.calls.append(("stop",))


@pytest.fixture
def control(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(lc, "focus_game", lambda: True)
    import wbcore.utils.params as p
    monkeypatch.setattr(p, "KEEP_GAME_OPEN", False)
    path = tmp_path / lc.FILE
    path.write_text("start 5")          # from an earlier session: not obeyed
    co = Coordinator()
    ctl = lc.LocalControl(co, str(path))
    assert not path.exists()

    def send(text):
        path.write_text(text)
        ctl.poll()
        return path.exists()
    yield co, send
    ctl._timer.stop()


def test_start_and_stop(control):
    co, send = control
    assert send("start 2") is False
    assert send("stop") is False
    assert co.calls == [("runs", 2), ("armed", "schemacraft"), ("start",), ("stop",)]


def test_a_second_start_and_nonsense_do_nothing(control):
    co, send = control
    co.running = True
    send("start")
    send("dance")
    assert co.calls == []


def test_off_without_the_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["v2_launcher.py"])
    assert lc.setup_local_control(None) is None
