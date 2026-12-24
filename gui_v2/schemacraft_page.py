# SPDX-License-Identifier: GPL-3.0-or-later
"""Schemacraft (beta) page: how many runs, and whether to stop at the weekly
pass EXP limit. The team comes from the game, so there is none to set."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .luxcavation_page import _spin
from .settings import load_section, save_section
from .theme import Sizing
from .widgets import Card, GhostButton, PageHeader, PrimaryButton

_SECTION = "schemacraft"

# The choices of the red "?" node, in the order of the game.
FINAL_BOSSES = ("Normal boss", "Unknown: Pierce, Lust, Pride",
                "Unknown: Blunt, Sloth, Envy", "Unknown: Blunt, Sloth, Pride")


class SchemacraftPage(QWidget):

    start_requested = Signal()
    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("root")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(Sizing.SPACE_XXL, Sizing.SPACE_XL,
                                 Sizing.SPACE_XXL, Sizing.SPACE_XL)
        outer.setSpacing(Sizing.SPACE_LG)

        header = PageHeader("Schemacraft", self)
        self._stop_btn = GhostButton("Stop", self)
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        header.add_action(self._stop_btn)
        outer.addWidget(header)

        card = Card("RUN SETUP", self)
        card.body.setSpacing(Sizing.SPACE_MD)
        row = QHBoxLayout()
        row.setSpacing(Sizing.SPACE_LG)
        row.addWidget(QLabel("Runs", card, objectName="settingTitle"))
        self._runs = _spin(1, card)
        row.addWidget(self._runs)
        self._weekly = QCheckBox("Stop at the weekly pass EXP limit", card)
        self._weekly.setChecked(True)
        row.addWidget(self._weekly)
        row.addStretch(1)
        self._start = PrimaryButton("Start Schemacraft", card)
        self._start.clicked.connect(self.start_requested.emit)
        row.addWidget(self._start)
        card.body.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(Sizing.SPACE_LG)
        row.addWidget(QLabel("Final boss", card, objectName="settingTitle"))
        self._boss = QComboBox(card)
        self._boss.addItems(FINAL_BOSSES)
        self._boss.setToolTip("What to choose at a red ? node: keep the usual "
                              "boss, or the one with these recommended types.")
        row.addWidget(self._boss)
        row.addStretch(1)
        card.body.addLayout(row)
        note = QLabel(
            "Beta. Takes the randomized team (+40% pass EXP) and the cards that "
            "add the most Craftpower. Schemas 1 to 3 are cleared, also "
            "past the roll limit, unless that makes the boss too strong; after that it heads for the boss and "
            "spends spare rolls on elites and respites, in Schema 5 on "
            "everything. A run in progress is "
            "continued. On a screen it does not know, the bot stops and saves "
            "a picture of it.", card, objectName="inlineMeta")
        note.setWordWrap(True)
        card.body.addWidget(note)
        outer.addWidget(card)
        outer.addStretch(1)

        self._own = True
        self._restore_state()
        self._runs.valueChanged.connect(self._save)
        self._boss.currentIndexChanged.connect(self._save)
        self._weekly.toggled.connect(self._save)

    def _restore_state(self):
        saved = load_section(_SECTION) or {}
        self._own = saved.get("bot") != "upstream"
        try:
            self._runs.setValue(int(saved.get("runs", 1)))
        except (TypeError, ValueError):
            pass
        self._weekly.setChecked(bool(saved.get("weekly_stop", True)))
        boss = saved.get("final_boss", 0)
        self._boss.setCurrentIndex(boss if boss in (1, 2, 3) else 0)

    def state(self) -> dict:
        return {"runs": self._runs.value(), "weekly_stop": self._weekly.isChecked(),
                "final_boss": self._boss.currentIndex()}

    def _save(self, *_):
        save_section(_SECTION, {**self.state(),
                                "bot": "fork" if self._own else "upstream"})

    # --- for the web window, which has a choice of two bots ---------------
    def chosen(self) -> bool:
        """This bot plays Schemacraft, not upstream's (wbcore.schema)."""
        return self._own

    def page_state(self) -> dict:
        s = self.state()
        return {"bot": "Fork" if self._own else "Upstream", "runs": s["runs"],
                "week": s["weekly_stop"], "boss": s["final_boss"]}

    def set_page(self, value: dict) -> dict:
        """Takes over what the web page holds; returns it as kept."""
        self._own = value.get("bot") != "Upstream"
        self._runs.setValue(int(value.get("runs") or 1))
        self._weekly.setChecked(bool(value.get("week", True)))
        boss = value.get("boss")
        self._boss.setCurrentIndex(boss if boss in (1, 2, 3) else 0)
        self._save()
        return self.page_state()

    def set_running(self, running: bool):
        self._start.setEnabled(not running)
        self._start.setText("Start Schemacraft")
        self._stop_btn.setEnabled(running)

    def set_arming(self, seconds: int):
        self._start.setText(f"Tab into game... {seconds}s" if seconds > 0
                            else "Start Schemacraft")
        self._start.setEnabled(seconds <= 0)
        self._stop_btn.setEnabled(seconds > 0)
