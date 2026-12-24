# SPDX-License-Identifier: GPL-3.0-or-later
"""Connects remote_control (the server client) to the run coordinator.

Off unless remote_config.json sits in the data folder (see
remote_config.example.json). The server sees the run state and the events
below, and can start and stop a Mirror Dungeon session and change its run
count, also while it runs. It can also change some Mirror Dungeon settings
(see _set_settings), as if they were changed on the Mirror Dungeon page.

Remote commands arrive on a background thread; they are re-dispatched to the
GUI thread through a signal, and the background thread waits for the result.
The state the server polls is refreshed on the GUI thread by a timer, so the
background thread never touches widgets.
"""

import logging
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

COMMAND_TIMEOUT = 60
FOREVER = 9999          # the Mirror Dungeon page's "forever" run count
STATE_REFRESH_MS = 1000
TEAM_SLOTS = 7          # the dashboard shows the first 7 rotation teams
# Settings a running session reads as it goes; the rest apply at the next start.
LIVE_SETTINGS = {"altf4", "enk_boxes"}


def _parse_runs(value):
    """Return -1 for ALL, a positive int, or raise ValueError."""
    if isinstance(value, str) and value.strip().upper() == "ALL":
        return -1
    runs = int(value)
    if not 1 <= runs <= 9999:
        raise ValueError("runs must be between 1 and 9999, or ALL")
    return runs


def _runs_out(count):
    return -1 if count >= FOREVER else count


class RemoteBridge(QObject):
    _dispatch = Signal(object)

    def __init__(self, coordinator):
        super().__init__(coordinator)
        self.co = coordinator
        self.ctrl = coordinator._controller
        self._state = {"running": False}
        self._lock = threading.Lock()
        self._reset_session()
        self._dispatch.connect(self._on_dispatch)
        self.ctrl.bot_started.connect(self._on_started)
        self.ctrl.bot_stopped.connect(self._on_stopped)
        self.ctrl.bot_warning.connect(self._on_warning)
        coordinator._tele_event.connect(self._on_tele)
        self._timer = QTimer(self)
        self._timer.setInterval(STATE_REFRESH_MS)
        self._timer.timeout.connect(self._refresh_state)
        self._timer.start()
        self._refresh_state()

    # --- session tracking (GUI thread) ------------------------------
    def _reset_session(self):
        self.runs_done = 0
        self.runs_failed = 0
        self.durations = []
        self.floor = None
        self.pack = None
        self.team = None
        self.activity = None
        self.run_started_at = None

    def _on_started(self):
        self._reset_session()
        self.run_started_at = time.time()
        self._event("Execution", "Started", "Script started")
        self._refresh_state()

    def _on_stopped(self):
        self._event("Execution", "Stopped", "Execution stopped")
        self.run_started_at = None
        self._refresh_state()

    def _on_warning(self, msg):
        text = next((ln for ln in str(msg or "").splitlines() if ln.strip()), "")
        if text and not text.startswith(("Detection check:", "Game window (")):
            self._event("Error", "Warning", text[:300])

    def _on_tele(self, event):
        if not isinstance(event, dict):
            return
        kind = event.get("kind")
        if kind == "phase":
            self.activity = str(event.get("name", "")) or self.activity
        elif kind == "floor":
            self.floor = int(event.get("floor", 0) or 0) or None
            self.pack = str(event.get("pack", "")) or None
            self._event("Floor", f"{self.floor}: {self.pack or '?'}", "",
                        floor=self.floor, pack=self.pack)
        elif kind == "run_result":
            completed = bool(event.get("completed"))
            duration = float(event.get("duration", 0) or 0)
            self.team = str(event.get("team") or "").title() or self.team
            mins, secs = divmod(int(duration), 60)
            message = f"{self.team or 'Team'} - {mins}:{secs:02d}"
            if completed:
                self.runs_done += 1
                self.durations.append(duration)
                self._event("Run", "Completed", message)
            else:
                self.runs_failed += 1
                self._event("Run", "Defeat", message)
            self.floor = self.pack = None
            self.run_started_at = time.time()

    def _event(self, name, value, message="", **data):
        import remote_control
        remote_control.push_event(name, value, message, **data)

    # --- state ------------------------------------------------------
    def _md_state(self):
        try:
            return self.co._md.state()
        except Exception:
            return {}

    def _refresh_state(self):
        """Build the state on the GUI thread; the sync thread only reads it."""
        import wbcore.utils.params as p
        running = self.ctrl.is_running()
        md = self._md_state()
        if running:
            target = _runs_out(int(getattr(p, "MD_RUNS_TARGET", 0) or 0))
        else:
            target = _runs_out(int(md.get("run_count", 1) or 1))
        pause_event = getattr(p, "pause_event", None)
        state = {
            "running": running,
            "mode": "md",
            "hard": md.get("difficulty", "Hard") in ("Hard", "Extreme"),
            "target_runs": target,
            "md_runs_completed": getattr(p, "MD_RUNS_DONE", None) if running else None,
            "runs_done": self.runs_done,
            "runs_failed": self.runs_failed,
            "floor": self.floor,
            "pack": self.pack,
            "team": self.team,
            "run_started_at": self.run_started_at if running else None,
            "avg_run_seconds": (sum(self.durations) / len(self.durations)
                                if self.durations else None),
            "paused": bool(running and pause_event is not None
                           and not pause_event.is_set()),
            "activity": (" · ".join(x for x in (self.activity, self.floor and f"F{self.floor}") if x)
                         or None) if running else None,
        }
        state.update(self.extra_state())
        with self._lock:
            self._state = state

    def extra_state(self):
        return {"settings": self.settings_state()}

    def settings_state(self):
        """The Mirror Dungeon settings the dashboard can change (GUI thread)."""
        import wbcore.utils.params as p
        md = self._md_state()
        running = self.ctrl.is_running()
        behaviour = md.get("behaviour") or {}
        hard = md.get("difficulty", "Hard") in ("Hard", "Extreme")
        teams = []
        for i, team in enumerate((md.get("teams") or [])[:TEAM_SLOTS]):
            runnable = self._runnable(team)
            teams.append({
                "slot": i,
                "name": str(team.get("name") or "Team"),
                # Every listed team is in the rotation; one with no status
                # keyword is skipped by the run.
                "active": runnable,
                "editing": False,
                "sinners": 1 if runnable else 0,
                # Arayashu is WorkerBee's SAIKAI custom run, set for the whole run.
                "arayashu": False,
                "bokgak": bool(team.get("bokgak", False)),
            })
        return {
            # A run reads these as it goes: while one runs, show what it will do.
            "altf4": bool(p.ALTF4 if running else behaviour.get("altf4", False)),
            "enk_boxes": int(p.ENK_BOXES if running else md.get("enk_boxes", 0) or 0),
            "enk_boxes_used": int(p.ENK_BOXES_USED) if running else 0,
            "hard": hard,
            "extreme": md.get("difficulty") == "Extreme",
            "bokgak_available": True,
            "teams": teams,
        }

    @staticmethod
    def _runnable(team):
        from .run_config import _STATUS_INDEX
        return any(a in _STATUS_INDEX for a in team.get("affinities") or [])

    def state(self):
        """Called from the sync thread."""
        with self._lock:
            return dict(self._state)

    # --- commands ---------------------------------------------------
    def handle(self, ctype, args):
        """Called from the command thread: run on the GUI thread and wait."""
        job = {"type": ctype, "args": args, "done": threading.Event(),
               "result": (False, "no result")}
        self._dispatch.emit(job)
        if not job["done"].wait(COMMAND_TIMEOUT):
            return False, "timed out waiting for the app"
        return job["result"]

    def handlers(self):
        return {"start": self._start, "stop": self._stop, "set_runs": self._set_runs,
                "set_settings": self._set_settings}

    @Slot(object)
    def _on_dispatch(self, job):
        try:
            self.co._settle()           # what the window has not handed over yet
            handler = self.handlers().get(job["type"])
            job["result"] = (handler(job["args"]) if handler
                             else (False, f"unknown command {job['type']!r}"))
        except Exception as error:
            logging.exception("Remote command failed")
            job["result"] = (False, f"error: {error}")
        finally:
            refresh = getattr(self.co._ui, "refresh_mirror", None)
            if callable(refresh):       # the web window shows what was changed
                refresh()
            self._refresh_state()
            job["done"].set()

    def _set_run_count(self, runs):
        self.co._md._run_count.setValue(FOREVER if runs == -1 else runs)

    def _start(self, args):
        co = self.co
        if self.ctrl.is_running() or co._countdown_timer.isActive():
            return False, "already running"
        if "runs" in args:
            self._set_run_count(_parse_runs(args["runs"]))
        co._arm_button_start(co._start_md, co._md, "md")
        if not co._countdown_timer.isActive():
            return False, "the app refused to start: check the setup on that PC"
        return True, ("starting Mirror Dungeon in "
                      f"{co._countdown_remaining} seconds; the game window must be in front")

    def _stop(self, args):
        co = self.co
        if not (self.ctrl.is_running() or co._countdown_timer.isActive()):
            return False, "not running"
        co._stop()
        return True, "stopped"

    def _set_runs(self, args):
        import wbcore.utils.params as p
        runs = _parse_runs(args.get("runs"))
        self._set_run_count(runs)
        label = "ALL" if runs == -1 else str(runs)
        if not self.ctrl.is_running():
            return True, f"runs set to {label}"
        p.MD_RUNS_TARGET = FOREVER if runs == -1 else runs
        return True, f"runs set to {label} (done so far: {p.MD_RUNS_DONE})"


    def _set_settings(self, args):
        """Change settings as the Mirror Dungeon page would (they are saved
        there). While a run goes on only Alt+F4 and the box limit can change,
        and they also change the run in progress."""
        import wbcore.utils.params as p
        md = self.co._md
        running = self.ctrl.is_running()
        if running and set(args) - LIVE_SETTINGS:
            return False, "stop the bot first: only Alt+F4 and the box limit can change during a run"
        done = []

        if "enk_boxes" in args:
            count = max(0, min(999, int(args["enk_boxes"])))
            changed = md._enk_boxes.value() != count or (running and p.ENK_BOXES != count)
            md._enk_boxes.setValue(count)
            if running:
                p.ENK_BOXES = count
            if changed:
                done.append(f"Enkephalin Boxes per session: {count}" + (" (this run too)" if running else ""))

        if "altf4" in args:
            value = bool(args["altf4"])
            toggle = md._behaviour["altf4"]
            changed = toggle.isChecked() != value or (running and p.ALTF4 != value)
            toggle.setChecked(value)
            if running:
                p.ALTF4 = value     # read when the runs end
            if changed:
                done.append(f"Close Limbus when finished {'on' if value else 'off'}"
                            + (" (this run too)" if running else ""))

        if args.get("extreme"):
            return False, "Extreme is not available in WorkerBee yet"
        if "hard" in args:
            want = "Hard" if args["hard"] else "Normal"
            if md._difficulty.selected() != want:
                md._difficulty._buttons[want].click()   # as a click on the page
                if md._difficulty.selected() != want:
                    return False, f"the app did not switch to {want}"
                done.append(f"{want} MD")

        teams = md._teams
        changed_teams = False
        for key, changes in sorted((args.get("teams") or {}).items()):
            i = int(key)
            if not 0 <= i < min(len(teams), TEAM_SLOTS):
                return False, f"there is no team {i + 1}"
            label = f"team {i + 1} ({teams[i].get('name') or 'Team'})"
            if "active" in changes and bool(changes["active"]) != self._runnable(teams[i]):
                return False, "WorkerBee runs every listed team: add or remove teams on that PC"
            if changes.get("arayashu"):
                return False, ("Arayashu is the SAIKAI custom run in WorkerBee: "
                               "turn it on in Mirror Dungeon on that PC")
            if "bokgak" in changes:
                value = bool(changes["bokgak"])
                if value and md._difficulty.selected() != "Hard":
                    return False, "Spring BokGak only exists in Hard mode"
                if bool(teams[i].get("bokgak", False)) != value:
                    if value:
                        teams[i]["bokgak"] = True
                    else:
                        teams[i].pop("bokgak", None)
                    changed_teams = True
                    done.append(f"{label} Spring BokGak {'on' if value else 'off'}")
        if changed_teams:
            md._rebuild_team_rows()
            md._save_state()

        if not done:
            return True, "nothing to change"
        return True, "; ".join(done)

def setup_remote(coordinator):
    """Start remote control if remote_config.json exists. Returns the bridge or None."""
    try:
        import remote_control
        from wbcore.utils.datadir import wb_data_dir
        from .splash import _read_version
    except Exception:
        logging.exception("Remote control unavailable")
        return None
    bridge = RemoteBridge(coordinator)
    client = remote_control.start(wb_data_dir(), _read_version(), bridge.state, bridge.handle)
    if client is None:
        bridge.deleteLater()
        return None
    return bridge
