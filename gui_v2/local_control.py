# SPDX-License-Identifier: GPL-3.0-or-later
"""Starts and stops runs from a script on this PC, for testing.

Off unless WorkerBee is started with --local-control. Then a line written to
control.txt in the data folder is carried out within a second and the file
removed: "start [runs]" (Schemacraft, with the game brought to the front),
"stop" or "quit"."""

import ctypes
import logging
import os
import sys

from PySide6.QtCore import QCoreApplication, QObject, QTimer

FLAG = "--local-control"
FILE = "control.txt"
POLL_MS = 500


def focus_game() -> bool:
    """Bring Limbus to the front; Windows only lets the thread that has the
    input do so, hence the attaching."""
    import wbcore.utils.params as p
    u = ctypes.windll.user32
    u.FindWindowW.restype = ctypes.c_void_p
    u.GetForegroundWindow.restype = ctypes.c_void_p
    game = u.FindWindowW(None, p.LIMBUS_NAME)
    if not game:
        return False
    game = ctypes.c_void_p(game)
    if u.IsIconic(game):
        u.ShowWindow(game, 9)
    front = ctypes.c_void_p(u.GetForegroundWindow())
    other = u.GetWindowThreadProcessId(front, None)
    mine = ctypes.windll.kernel32.GetCurrentThreadId()
    joined = bool(other) and other != mine and u.AttachThreadInput(mine, other, True)
    try:
        # Windows lets a process take the foreground right after a key of its
        # own; Alt alone does nothing.
        u.keybd_event(0x12, 0, 0, 0)
        u.keybd_event(0x12, 0, 2, 0)
        u.BringWindowToTop(game)
        u.SetForegroundWindow(game)
    finally:
        if joined:
            u.AttachThreadInput(mine, other, False)
    return u.GetForegroundWindow() == game.value


class LocalControl(QObject):

    def __init__(self, coordinator, path):
        super().__init__(coordinator)
        self.co, self.path = coordinator, path
        import wbcore.utils.params as p
        p.KEEP_GAME_OPEN = True     # whatever "Close Limbus when finished" says
        self._drop()                # nothing left over from an earlier session
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.poll)
        self._timer.start()
        logging.info("Local control: waiting for commands in %s", path)

    def _drop(self):
        try:
            os.remove(self.path)
        except OSError:
            pass

    def poll(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                words = fh.read().split()
        except (OSError, ValueError):
            return
        if not words:
            return                  # still being written
        self._drop()
        command = {"start": self.start, "stop": self.stop, "quit": self.quit}.get(words[0])
        if command is None:
            logging.warning("Local control: unknown command %r", words[0])
            return
        logging.info("Local control: %s", " ".join(words))
        command(words[1:])

    def start(self, args):
        co = self.co
        if co._controller.is_running() or co._countdown_timer.isActive():
            logging.warning("Local control: already running")
            return
        if args and args[0].isdigit():
            co._schemacraft._runs.setValue(int(args[0]))
        co._arm_button_start(co._start_schemacraft, co._schemacraft, "schemacraft")
        if not focus_game():
            logging.warning("Local control: could not bring the game to the front")
        if co._countdown_timer.isActive():      # no one needs the time to switch
            co._countdown_remaining = 0
            co._on_countdown_tick()

    def stop(self, _args=()):
        self.co._stop()

    def quit(self, _args=()):
        self.stop()
        self._quit_when_stopped()

    def _quit_when_stopped(self):
        if self.co._controller.is_running():
            QTimer.singleShot(200, self._quit_when_stopped)
        else:
            QCoreApplication.quit()


def setup_local_control(coordinator):
    if FLAG not in sys.argv:
        return None
    from wbcore.utils.datadir import wb_data_dir
    return LocalControl(coordinator, os.path.join(wb_data_dir(), FILE))
