# SPDX-License-Identifier: GPL-3.0-or-later
"""Schemacraft (beta): the run loop.

Look at the screen, do the one thing that screen asks for, look again. The
fights play themselves. A screen nobody has shown the bot yet ends the run
with a picture of it, rather than with guessed clicks.

The route (schemacraft_vision.Board): in schemas 1 to 3 nodes are cleared also
past the roll limit, unless the boss gets too strong by it; after that it goes
to the boss, by way of the elites there are rolls to spare for."""

import itertools
import json
import logging
import os
import random
import time

import cv2

from bridge.bridge import BridgeError

from . import schemacraft_vision as v
from .utils import params as p
from .utils import telemetry as tele
from .utils.profiles import randomize_with_profile
from .utils.utils import (StopExecution, close_limbus, debug_dir, gui, now,
                          pause, screenshot, win_click,
                          win_dragTo, win_get_position, win_moveTo)

WEEKLY_LIMIT = 1000
UNKNOWN_LIMIT = 45          # seconds on a screen that is not recognised
UNKNOWN_IN_FIGHT = 10 * 60  # fights hang for minutes at times, then go on
BATTLE_LIMIT = 15 * 60      # seconds in one fight
EVENT_SCROLLS = 6
MOST_NOTCHES = 30               # of the wheel, to the end of any list of choices
EGO_ANIMATIONS = 60         # seconds after which none can be left in the queue
BRIDGE_LIMIT = 5            # commands the mouse device may miss in ten minutes
SAME_LIMIT = 10             # times one screen is handled without it changing

DIE = (1602, 815)
ENTER = (1688, 964)
TO_BATTLE = (1715, 967)
CONFIRM = (1713, 989)
CONFIRM_PACK = (1748, 990)
CONFIRM_ELITE = (1693, 1020)
# What a Temptation is weighed with, in Craftpower: a roll (going without is
# a level for the enemies), who leaves a full team, and what is worth the while.
A_ROLL, A_ROLL_LATE, A_FIGHTER, A_SLIVER = 8, 20, 20, 10
EQUIP = (1562, 920)         # one of two E.G.O for the same place
SELECT = (1673, 905)
COMMENCE = (1715, 980)
DEAL_TEAM = (1474, 983)     # Reshuffle Randomized Team; also deals the first one
PARK = (1560, 480, 1730, 680)   # nothing reacts to the cursor in here

# Target sizes: the click lands anywhere in one, as with the template clicks
# of the other modes.
BUTTON = (120, 30)
CARD = (130, 150)
NODE = (56, 56)

# Looking around the map: the train is dragged near each corner in turn, so it
# stays in sight and tells where everything is. That shows about 4 nodes to
# either side, 2 up and 2 down.
CORNERS = ((1360, 740), (1360, 210), (420, 210), (420, 740))
IN_SIGHT = (200, 100, 1480, 820)    # nodes centred in here can be clicked
TEAM_MENU = (1752, 74)      # opened and closed, it puts the map back on the train
# Craftpower an identity has to add, by schema; for less its sliver is taken,
# as upties count for more the later it gets. One who joins (less who has to
# leave), and one who only replaces the sinner's own.
WORTH_A_PLACE = {1: 5, 2: 10}
WORTH_A_SWAP = {1: 10, 2: 15}
WORTH_LATER = 15, 20        # the same from schema 3 on
# Sliver buttons of the Respite, in this order: 3 E.G.O slivers for a universal
# one, uptie an identity, threadspin an E.G.O.
# The exchange gives one for three: only for what is left over.
SLIVERS = (("uptie", (474, 780)), ("threadspin", (474, 707)), ("exchange", (203, 587)))
LOOK_AGAIN = 3              # nodes from where the map was last looked over; rows count double


class UnknownScreen(RuntimeError):
    pass


def frame():
    img = screenshot()
    if img.shape[:2] != (1080, 1920):
        img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
    return img[:, :, :3]


def _wait(seconds):
    end = time.time() + seconds
    while True:
        if getattr(p, "stop_event", None) is not None and p.stop_event.is_set():
            raise StopExecution
        left = end - time.time()
        if left <= 0:
            return
        time.sleep(min(0.2, left))


def _tap(point, wait=0.8, size=BUTTON):
    win_click(*point, tsize=size)
    _wait(randomize_with_profile(wait))


def _park():
    """Take the cursor off what is read, somewhere else each time."""
    x, y = win_get_position()
    if not (PARK[0] <= x <= PARK[2] and PARK[1] <= y <= PARK[3]):
        win_moveTo(random.randint(PARK[0], PARK[2]), random.randint(PARK[1], PARK[3]))


def _scroll(down, notches):
    """Turn the wheel a notch at a time, unevenly, the mouse resting."""
    for _ in range(notches):
        gui.scroll(-1 if down else 1)
        _wait(random.uniform(0.04, 0.16))


def _list_at_rest():
    """The choices once they stand still: past the end they spring back."""
    seen = v.choice_list(frame())
    for _ in range(8):
        _wait(random.uniform(0.15, 0.25))
        new = v.choice_list(frame())
        if v.same_picture(seen, new):
            return new
        seen = new
    return seen


def _scroll_until(down, there):
    """Scroll the choices of an event until there() finds what is looked for,
    or until that moves them no more."""
    win_moveTo(random.randint(1450, 1600), random.randint(300, 600))
    seen, turned, moved, still = _list_at_rest(), 0, False, 0
    while turned < MOST_NOTCHES and not there():
        notches = random.randint(2, 4)
        _scroll(down, notches)
        turned += notches
        _wait(random.uniform(0.15, 0.35))
        new = _list_at_rest()
        if v.same_picture(seen, new):
            still += 1
            if moved or still == 2:     # the first turn may have been missed
                return
        else:
            moved, still = True, 0
        seen = new


def _until(check, timer):
    """The first frame `check` holds for, or None when the time is up."""
    end = time.time() + timer
    while time.time() < end:
        img = frame()
        if check(img):
            return img
        _wait(0.3)
    return None


def _progress_file():
    from .utils.paths import BASE_PATH
    return os.path.join(BASE_PATH, "config", "schemacraft_progress.json")


def load_progress():
    """(schema, board, step under way) of a run left unfinished. The board is
    None when it is not known."""
    try:
        with open(_progress_file(), encoding="utf-8") as fh:
            data = json.load(fh)
        schema = min(5, max(1, int(data["schema"])))
    except (OSError, ValueError, KeyError, TypeError):
        return 1, None, None
    try:
        pending = data["pending"]
        return schema, v.Board.from_dict(data["board"]), pending and tuple(pending)
    except (KeyError, TypeError, ValueError):
        return schema, None, None


def save_progress(schema, board, pending=None):
    try:
        os.makedirs(os.path.dirname(_progress_file()), exist_ok=True)
        with open(_progress_file(), "w", encoding="utf-8") as fh:
            json.dump({"schema": schema, "board": board.to_dict(), "pending": pending}, fh)
    except OSError as exc:
        logging.warning("Schemacraft: could not save the progress (%s)", exc)


class Run:
    """State of the run in progress and one method per screen."""

    def __init__(self, stop_at_limit=True, final_boss=0):
        self.final_boss = final_boss    # 1 to 3: of the red question mark
        self.stop_at_limit = stop_at_limit
        self.won_at = 0             # when a fight was last counted as won
        self.schema, self.board, self.pending = load_progress()
        self.loaded = True          # not yet compared with the game's map
        if self.board is None:
            self.board = v.Board()
            self.board.partial = True
        # `pending` is the step being entered, relative
        self.counted = False        # this schema's clear is already counted
        self.finished = False       # the results were confirmed
        self.limit_hit = False
        self.looked = None          # where the map was last looked over
        self.follows = [1.5, 1.45]   # map moved per mouse moved, sideways and up
        self.dealt = False          # the tab is chosen, the team comes next
        self.counted_won = False
        self.pack = None            # what is known of the open pack
        self.full = 0               # the schema the team was found full in
        self.backed_out = False     # of a team limit the bot was started at
        self.elite = False          # an elite reward is being chosen
        self.no_recruit = False     # not worth who would have to leave
        self.spent = []             # sliver buttons pressed in this Respite
        self.kind = self.board.heading      # of the node last gone to
        self.losing = []            # the fight, at the last three looks
        self.winning = []           # the same
        self.switches = True        # a click on a card lets go of the one before
        self.tumbling = []          # the same: one stagger leads to the next
        self.rolls = None           # left on the map, None when not known
        self.next_ego = self.used_ego = 0
        self.queued = {}            # fighter: when an E.G.O was last clicked
        self.scrolled = 0           # times the choices of an event were
        self.retries = 0            # presses of Retry that led to no fight
        self.unseen = 0             # times in a row the train was not found
        self.vain = (None, 0)       # the node clicked in vain, and how often
        self.unrolled = 0           # clicks on the die in a row that did nothing

    # --- the run ---
    def on_title(self, img):
        logging.info("Schemacraft: the game was just started, going in")
        _tap((960, 834), 4.0, (180, 40))

    def on_drive(self, img):
        _tap(v.find(img, "drive", (530, 400, 270, 160)), 2.0)

    def on_menu(self, img):
        week = v.read_number(img, v.WEEKLY_MENU)
        if week is not None:
            logging.info("Schemacraft: weekly pass EXP %d/%d", week, WEEKLY_LIMIT)
        # A run in progress is always played on: starting afresh drops it.
        go_on = v.find(img, "continue", (1500, 860, 280, 110))
        if self.stop_at_limit and week is not None and week >= WEEKLY_LIMIT:
            self.limit_hit = True
            return
        if go_on:
            logging.info("Schemacraft: continuing, schema %d", self.schema)
            _tap(go_on, 2.0)
            return
        self._new_schema(1)
        start = v.find(img, "fresh", (1500, 740, 280, 90)) or \
            v.find(img, "entermode", (1500, 860, 280, 110))   # no run to continue
        if start:
            _tap(start, 2.0)

    def on_startteam(self, img):
        self._new_schema(1)
        if not v.is_blue_button(img, *COMMENCE):
            # Empty so far. Randomize Team (+40% pass EXP) is only a tab.
            if self.dealt:
                _tap(DEAL_TEAM, 2.5)
            else:
                _tap((732, 72))
            self.dealt = not self.dealt
            return
        logging.info("Schemacraft: starting with the randomized team")
        _tap(COMMENCE, 2.0)

    def _new_schema(self, n):
        self.board = self.board.following(self.pending) if n > max(1, self.schema) \
            else v.Board()
        self.schema = n
        self.looked = None
        self.pending = None
        self.loaded = False
        save_progress(n, self.board)

    def on_final(self, img):
        week = v.read_number(img, v.WEEKLY_FINAL)
        if week is not None:
            logging.info("Schemacraft: run over, weekly pass EXP %d/%d",
                         week, WEEKLY_LIMIT)
            self.limit_hit = self.stop_at_limit and week >= WEEKLY_LIMIT
        if not self.finished:
            _keep_picture()             # tells a won last fight from a lost one
        lost = v.find(img, "failed", (30, 90, 330, 60), 0.75) is not None
        if not self.finished and not lost:
            logging.info("Schemacraft: the final boss is beaten")
        # By the time: a screen in between can have cleared counted_won.
        just_counted = self.counted_won or time.time() - self.won_at < 60
        if just_counted and lost and not self.finished:
            # There is no Retry on the report of the last try to tell it by.
            p.RUN_BATTLES_WON -= 1
            p.RUN_BATTLES_LOST = int(getattr(p, "RUN_BATTLES_LOST", 0) or 0) + 1
            logging.warning("Schemacraft: the last fight was lost, the run "
                            "ended in schema %d", self.schema)
        self.counted_won = False
        self._new_schema(1)
        self.finished = True
        _tap((1677, 990), 2.0)

    # --- the map ---
    def on_map(self, img):
        self.counted = False
        self.spent = []
        self.pack, self.backed_out = None, False
        self.elite = self.no_recruit = False
        _park()
        img, view = self._settled_map()
        if view is None:
            if v.scene(frame()) == "map":
                self.unseen += 1
                logging.info("Schemacraft: the train is out of sight, resetting the map%s",
                             f", see {_keep_picture()}" if self.unseen == 2 else "")
                self._reset_map()
            return
        self.unseen = 0
        shown = v.schema_number(img)
        if shown is not None and shown != self.schema:
            logging.info("Schemacraft: the map says schema %d (not %d)",
                         shown, self.schema)
            self._new_schema(shown)
            self.board.partial = True
        if self.loaded:
            self._check_loaded(view)
        if self.pending is not None:
            # The step was taken; whatever was there is behind us.
            self.board.moved(self.pending)
            self.pending = None
        self.board.update(view)
        level = v.enemy_level(img)
        if level is not None:       # surer than counting the rolls
            self.board.over = level
        save_progress(self.schema, self.board)
        if not v.rolled(img) and self._look_around(view):
            save_progress(self.schema, self.board)
            return                  # the map is read anew before the roll
        if not v.rolled(img):
            logging.info("Schemacraft: schema %d, rolling (%s left)",
                         self.schema, v.rolls_left(img))
            if v.rolls_left(img) == 0:
                self.board.over += self.schema
                save_progress(self.schema, self.board)
            _tap(DIE, 1.0, (50, 50))
            if _until(lambda f: v.scene(f) == "map" and v.rolled(f), 8) is None:
                self._not_rolled()
            else:
                self.unrolled = 0
            _wait(randomize_with_profile(0.8))
            return

        rolls = self.rolls = v.rolls_left(img)
        die = v.die_value(img) or 1
        self.board.complete(view, die)
        self.board.hint = v.final_boss_way(img)
        if self.board.boss() is None and self.schema > v.FREE_SCHEMAS:
            for _ in range(5):          # it pulses
                if self.board.hint:
                    break
                _wait(0.35)
                self.board.hint = v.final_boss_way(frame())
        step = self.board.choose(view, self.schema, rolls, die)
        if step is None:
            logging.info("Schemacraft: nothing to go to on this map: %s", view.nodes)
            return                  # SAME_LIMIT ends it if that stays so
        logging.info("Schemacraft: schema %d, rolled %d, %s node at %s (%s rolls "
                     "left, %d uncleared seen)", self.schema, die,
                     view.kinds.get(step) or view.nodes[step], step, rolls,
                     len(self.board.uncleared()))
        if self.board.hint and self.board.boss() is None:
            logging.info("Schemacraft: the final boss is %.1f right, %.1f down",
                         *self.board.hint)
        self.kind = self.board.heading = view.kinds.get(step) or view.nodes[step]
        self.board.lost = 0
        at = self._in_sight(view, step)
        if at is None:
            self._reset_map()
            return
        _tap(at, 0.6, NODE)
        if _until(lambda f: v.scene(f) == "node", 4) is not None:
            self.pending = step
        else:
            after = frame()
            if v.scene(after) == "map" and not v.rolled(after):
                self.pending = step         # a cleared node is walked to at once
            elif v.scene(after) in ("map", "unreachable"):
                self._in_vain(step, at)
        save_progress(self.schema, self.board, self.pending)

    def _in_vain(self, step, at):
        """The click on that node led nowhere. The second time it is out of
        reach, whatever the map looks like, and another one is chosen."""
        node = (self.board.train[0] + step[0], self.board.train[1] + step[1])
        times = self.vain[1] + 1 if self.vain[0] == node else 1
        self.vain = (node, times)
        logging.info("Schemacraft: the click on the node at %s, on the screen at %s, "
                     "did nothing", step, tuple(at))
        if times >= 2:
            self.board.refused.add(node)
            logging.info("Schemacraft: leaving that node out from now on, see %s",
                         _keep_picture())

    def _not_rolled(self):
        """The click on the die did nothing. Let go of the mouse, and from the
        second time on see whether the game takes clicks at all."""
        self.unrolled += 1
        logging.warning("Schemacraft: the die did not roll (%d in a row)", self.unrolled)
        gui.mouseUp()
        if self.unrolled < 2 or v.scene(frame()) != "map":
            return
        if self._reset_map():
            logging.info("Schemacraft: other buttons do react")
        elif self.unrolled >= 4:
            _give_up("the game does not react to clicks (does it to yours? If "
                     "not, restart the game; if so, plug the mouse device in again)")

    def _check_loaded(self, view):
        """The map kept from before a restart, if it still is the one shown."""
        self.loaded = False
        if self.board.partial and not self.board.nodes:
            return                      # none was kept
        for step in (self.pending, None):
            if self.board.fits(view, step or (0, 0)):
                self.pending = step
                logging.info("Schemacraft: going on with the known map of %d nodes",
                             len(self.board.nodes))
                return
        logging.info("Schemacraft: the known map does not fit, starting it anew")
        self.board, self.pending, self.looked = v.Board(), None, None
        self.board.partial = True

    def _look_at_ends(self, view):
        """Drag only the places into sight that a line leads to."""
        for end in self.board.unseen():
            if end in self.board.nodes:
                continue                # came into sight with another
            here = self.board.train
            if self._in_sight(view, (end[0] - here[0], end[1] - here[1])) is None:
                break
            _img, seen = self._settled_map(0.25)
            if seen is None:
                break
            view = seen
            self.board.update(view)
            if end not in self.board.nodes:
                self.board.nothing.add(end)
        logging.info("Schemacraft: followed the lines out of sight, %d to do",
                     len(self.board.uncleared()))
        self._reset_map()

    def _look_around(self, view):
        """Drag the map about to see all of it. True when it was moved.

        The game shows the tiles only as far as the rolls went, so there is
        nothing to see at the start. Only when no way to an uncleared node is
        known, so at a dead end or before the boss, and not again until another
        node was done; and now and then while no boss was seen. With the boss
        known and no line leading out of sight there is nothing to look for."""
        here = self.board.train
        if self.board.to_do():
            return False
        known = self.board.boss() and not self.board.partial
        if known and not self.board.unseen():
            return False
        if self.looked is not None:
            done, (c, r) = self.looked
            strayed = abs(c - here[0]) + 2 * abs(r - here[1]) > LOOK_AGAIN
            if done == self.board.done and (self.board.boss() or not strayed):
                return False
        self.looked = (self.board.done, here)
        if known:
            self._look_at_ends(view)
            return True
        self.board.partial = False
        for goal in CORNERS:
            for _ in range(3):
                at = view.at[0, 0]
                want = (goal[0] - at[0], goal[1] - at[1])
                if abs(want[0]) < 140 and abs(want[1]) < 140:
                    break
                seen = self._drag_map(view, *want)
                if seen is None:
                    logging.info("Schemacraft: lost sight of the train looking around")
                    self._reset_map()
                    return True
                view = seen
                self.board.update(view)
                if abs(view.at[0, 0][0] - at[0]) + abs(view.at[0, 0][1] - at[1]) < 40:
                    break           # the map ends here, or does not follow
        self._reset_map()
        logging.info("Schemacraft: map of %d nodes, %d to do, boss %s",
                     len(self.board.nodes), len(self.board.uncleared()),
                     "seen" if self.board.boss() else "not seen")
        return True

    def _pull(self, dx, dy, view=None):
        """Drag the mouse that far, around the middle of the map, where no
        button is. Not from a node of the view: that can count as a click on
        it and open what it is."""
        start = _off_nodes(view, lambda spread: (
            900 - dx // 2 + random.randint(-spread, spread),
            480 - dy // 2 + random.randint(-spread, spread)))
        win_moveTo(*start)
        win_dragTo(start[0] + dx, start[1] + dy, duration=randomize_with_profile(0.7))
        _park()

    def _drag_map(self, view, dx, dy, beyond=False):
        """Move the map by about that much; the new view, or None when the
        train cannot be found (`beyond`: it may go out of sight, the view is
        then the old one, moved). The map does not move as far as the mouse, and
        not the same sideways as up: how far is learned on the way."""
        pull = [int(max(-most, min(most, want / ratio))) for want, ratio, most
                in zip((dx, dy), self.follows, (620, 340))]
        self._pull(*pull, view)
        _img, seen = self._settled_map(0.25)
        if seen is None and beyond:
            seen = self._beyond(view, pull)
        if seen is None:
            self._pull(-pull[0], -pull[1])
            self.follows = [min(3.0, f * 1.5) for f in self.follows]
            return self._settled_map()[1]
        for i in (0, 1):
            moved = seen.at[0, 0][i] - view.at[0, 0][i]
            if abs(pull[i]) >= 100 and moved * pull[i] > 0 and abs(moved) > 60:
                self.follows[i] = max(0.6, min(3.0, moved / pull[i]))
        logging.info("Schemacraft: looking around, train at %s, %d nodes in sight",
                     seen.at[0, 0], len(seen.nodes))
        return seen

    def _beyond(self, view, pull):
        """The view after a pull that took the train out of sight, or None."""
        x, y = view.at[0, 0]
        tc, tr = self.board.train
        at = v.train_beyond(
            frame(), (x + pull[0] * self.follows[0], y + pull[1] * self.follows[1]), view.step,
            {(c - tc, r - tr) for (c, r), s in self.board.nodes.items() if s == v.CLEARED})
        if at is None:
            return None
        moved = v.View(dict(view.nodes), {n: (a + at[0] - x, b + at[1] - y)
                                          for n, (a, b) in view.at.items()})
        moved.step = view.step
        return moved

    def _in_sight(self, view, step):
        """Where to click for that node, after dragging it into sight when it
        is not; None when that did not work."""
        for _ in range(3):
            x, y = view.at.get(step) or (
                round(view.at[0, 0][0] + step[0] * view.step),
                round(view.at[0, 0][1] + step[1] * view.step))
            if IN_SIGHT[0] <= x <= IN_SIGHT[2] and IN_SIGHT[1] <= y <= IN_SIGHT[3]:
                return x, y
            dx = max(IN_SIGHT[0] + 80 - x, 0) or min(IN_SIGHT[2] - 80 - x, 0)
            dy = max(IN_SIGHT[1] + 80 - y, 0) or min(IN_SIGHT[3] - 80 - y, 0)
            view = self._drag_map(view, dx, dy, beyond=True)
            if view is None:
                return None
        return None

    def _reset_map(self):
        """Put the map back on the train. True when the game reacted."""
        _tap(TEAM_MENU, 1.0, (30, 30))
        for _ in range(3):
            if _until(lambda f: v.scene(f) == "map" or None, 0.5) is None:
                gui.press("esc")        # the menu is open
                if _until(lambda f: v.scene(f) == "map", 4) is not None:
                    _wait(0.5)
                    return True
            else:
                _wait(0.7)
        return False

    def _settled_map(self, look=0.5):
        """The map once it stopped gliding and fading: two looks that agree. If
        something on it keeps changing while the train stays where it is, what
        most looks show."""
        before, gone, still = None, 0, []
        for _ in range(8):
            _wait(look)
            img = frame()
            if v.scene(img) != "map":
                break
            view = v.read_map(img)
            stays = view is not None and before is not None and \
                abs(view.at[0, 0][0] - before.at[0, 0][0]) < 4 and \
                abs(view.at[0, 0][1] - before.at[0, 0][1]) < 4
            if stays and view.nodes == before.nodes and view.edges == before.edges:
                return img, view
            if view is not None:
                still = [*still, view] if stays else [view]
            if len(still) >= 5:
                logging.info("Schemacraft: the map keeps changing (%s), taking what "
                             "most looks show", _changes(still))
                return img, v.agreed(still)
            before, gone = view, 0 if view else gone + 1
            if gone == 4:
                break
        return None, None

    def on_unreachable(self, img):
        """A node out of reach was clicked, and what it is covers the die.
        A click beside the nodes closes that, else Esc."""
        logging.info("Schemacraft: closing a node that is out of reach")
        view = v.read_map(img) or v.View({}, {})
        view.at["shown"] = (960, 540)       # it was moved to the middle
        _tap(_off_nodes(view, lambda _spread: (random.randint(350, 1350),
                                               random.randint(250, 750))), 1.0, (20, 20))
        if v.scene(frame()) == "unreachable":
            gui.press("esc")
            _wait(1.0)

    def on_node(self, img):
        if self.pending is None:
            self.board = v.Board()          # started here: where from is not known
            self.board.partial = True
            self.looked = None
        _tap(ENTER, 1.5)

    # --- fights ---
    def on_prebattle(self, img):
        _tap(TO_BATTLE, 3.0)
        _park()

    def on_battle(self, img):
        self.retries = 0
        self.counted_won = False
        _wait(2.0)
        self._use_ego(img)

    def _use_ego(self, img):
        """Now and then a round of E.G.O, queued one after the other: the
        highest that is ready, one for each fighter. Not in the common fights,
        they are won without, unless one is being lost. Then corrosion is risked
        too. Not in a hard one either while it is being won by far. With two of
        ours staggered in it there is no waiting any more: the others get hit
        for them and are next. Until then sanity is saved. The last
        try of a fight goes all out from the start. A fight of unknown
        kind counts as a hard one."""
        self.losing = [*self.losing[-2:], v.losing(img)]
        last = self.board.lost >= 2             # there is nothing to save for
        desperate = last or sum(self.losing) > 1        # one look can be wrong
        self.winning = [*self.winning[-2:], v.winning(img)]
        if sum(self.winning) > 1:               # an animation can hide the bars
            return
        down = v.staggered(img)
        self.tumbling = [*self.tumbling[-2:], down > 1]
        tumbling = self.kind != "fight" and sum(self.tumbling) > 1
        if self.kind == "fight" and not desperate or \
                time.time() < self.next_ego and not tumbling and not last:
            return
        desperate = desperate or tumbling
        careful = not desperate and not down and v.health(img)[0] > 0.7
        # A second click on one that still waits in the queue would cancel it.
        for left in [k for k, at in self.queued.items() if time.time() - at > 20]:
            del self.queued[left]
        used, cut_short = set(), False
        while len(used) < 8:
            # Each one takes sin resources, so what is ready is read anew.
            ready = [c for c in v.ego_ready(img, desperate, careful) if not any(
                abs(c[0] - 53 * c[2] - left) < 60 for left in (*used, *self.queued))]
            if not ready:
                break
            random.shuffle(ready)
            x, y, slot = max(ready, key=lambda card: card[2])
            used.add(x - 53 * slot)
            _tap((x, y), 0.35, (26, 60))
            img = frame()
            if v.scene(img) != "battle":
                cut_short = True        # its animation has begun
                break
        if used:
            logging.info("Schemacraft: queued %d E.G.O, of %s%s", len(used), sorted(used),
                         f", {down} staggered: also below 0 sanity" if tumbling else
                         ", last try: also below 0 sanity" if last else
                         ", losing: also below 0 sanity" if desperate else
                         ", saving sanity" if careful else "")
            self.queued.update(dict.fromkeys(used, time.time()))
            win_moveTo(random.randint(700, 1200), random.randint(200, 420))
            self.used_ego = time.time()
            # The others that were ready get their turn right after it.
            self.next_ego = time.time() + (0 if cut_short else random.uniform(4, 9))

    def speed_up(self):
        """Hold the mouse while an E.G.O animation hides the fight. False when
        none was used lately."""
        if time.time() - self.used_ego > EGO_ANIMATIONS:
            return False
        win_moveTo(random.randint(700, 1200), random.randint(200, 420))
        end = time.time() + 15
        gui.mouseDown()
        try:
            while time.time() < end and v.scene(frame()) is None:
                _wait(0.2)
        finally:
            gui.mouseUp()
        return True

    def on_report(self, img):
        retry = v.find(img, "retry", (1240, 940, 160, 100))
        if retry and self.retries < 2:
            if not self.retries:
                self.board.lost += 1
                save_progress(self.schema, self.board, self.pending)
            self.retries += 1       # back to 0 when the fight does start
            p.RUN_BATTLES_LOST = int(getattr(p, "RUN_BATTLES_LOST", 0) or 0) + 1
            logging.warning("Schemacraft: fight lost, trying again")
            _tap(retry, 2.0, (70, 26))
            return
        if retry:
            logging.warning("Schemacraft: fight lost, no tries left")
        elif not self.counted_won:      # the report can be slow to close
            p.RUN_BATTLES_WON = int(getattr(p, "RUN_BATTLES_WON", 0) or 0) + 1
            self.counted_won = True     # until the results say otherwise
            self.won_at = time.time()
            logging.info("Schemacraft: fight %d over", p.RUN_BATTLES_WON)
            if self.schema >= 5 and self.kind in (v.BOSS, None):
                _keep_picture()
        _tap(CONFIRM, 1.5)

    # --- rewards ---
    def _press(self, point, wait=1.5):
        """Press a button that must be lit first. False when it is not."""
        if _until(lambda f: v.is_blue_button(f, *point), 1.5) is None:
            return False
        _tap(point, wait)
        # The next screen can be slow to come up: a second round of clicks on
        # this one would land on it.
        _until(lambda f: not v.is_blue_button(f, *point) or None, 4)
        _wait(0.4)
        return True

    def on_packchoice(self, img):
        self.counted_won = False
        self.pack = None
        packs = v.pack_tiers(img)
        x, tier = max(packs, key=lambda c: (c[1], -c[0]))
        logging.info("Schemacraft: packs of tier %s, opening tier %d",
                     [t for _x, t in packs], tier)
        _tap((x, 480), size=(220, 220))
        self._press(CONFIRM_PACK)

    @staticmethod
    def _choose(x, chosen=True, tries=3):
        """Click a card until it is chosen (or not); False when it stays. A
        second click would undo the first, so not before it is sure that the
        first did nothing: the frame can be slow, or lit by the mouse."""
        def done(f):
            return v.card_chosen(f, x) == chosen or None

        if done(frame()):
            return True
        for _ in range(tries):
            _tap((x, 520), 0.4, CARD)
            if _until(done, 1.2) is not None:
                return True
            if tries == 1:
                break
            _park()
            if _until(done, 1.0) is not None:
                return True
            logging.info("Schemacraft: the card at %d is not %s, clicking again",
                         x, "chosen" if chosen else "let go")
            _keep_picture()
        return False

    def _as_sliver(self, x):
        """Take that identity as a sliver; it stays chosen."""
        if x not in self.pack["slivers"]:
            _tap((x + 54, 288), 0.7, (60, 16))
            self.pack["slivers"].add(x)
        self._choose(x)

    def _worth(self, swap=False):
        """Craftpower an identity has to bring to be more than a sliver."""
        table, later = (WORTH_A_SWAP, 1) if swap else (WORTH_A_PLACE, 0)
        return table.get(self.schema, WORTH_LATER[later])

    def _rate(self, img, cards):
        """What each card of the pack does to the Craftpower by itself: what
        changes when it is clicked, so that none has to be let go for it. In any
        order, as a person would. At the end only the best of each kind are
        still chosen."""
        gains, held, shown = {}, [], 0
        for x, kind in random.sample(cards, len(cards)):
            same = [c for c, k in held if k == kind]
            if same and self.switches and not self._choose(x, tries=1):
                self.switches = False
                logging.info("Schemacraft: a card has to be let go before the next")
            if same and not self.switches and not v.card_chosen(frame(), x):
                for c in same:
                    self._choose(c, False)
                held = [h for h in held if h[1] != kind]
                shown = sum(gains[c] for c, _k in held)
            if not self._choose(x):
                continue
            _wait(0.35)                     # the number comes after the frame
            img_now = frame()
            total = v.craftpower_change(img_now)
            if total == shown:              # no change, or not there yet
                _wait(0.6)
                img_now = frame()
                total = v.craftpower_change(img_now)
            held = [h for h in held if v.card_chosen(img_now, h[0])]
            gains[x] = total - sum(gains[c] for c, _k in held)
            held.append((x, kind))
            shown = total
        for kind in {k for _c, k in held}:
            best = max((c for c, k in cards if k == kind and c in gains), key=gains.get)
            same = [c for c, k in held if k == kind]
            if len(same) == 1 and self.switches:
                self._choose(best)              # lets go of the other one
                continue
            for c in same:
                if c != best:
                    self._choose(c, False)
        self.pack = {
            "cards": cards, "gains": gains, "slivers": set(),
            "swaps": {x for x, kind in cards if kind == "id" and v.card_replaces(img, x)},
            "room": 0 if self.full == self.schema else v.team_room(img, self.schema),
            "allow": len(cards),    # how many may push someone out
            "over": 0, "base": 0}
        logging.info("Schemacraft: pack cards %s", {
            kind: [gains.get(x) for x, k in cards if k == kind] for kind in ("id", "ego")})

    def _settle(self, joining):
        """All are chosen. There is a free place for the best of those who join;
        the others push someone out, and are slivers if that is not worth it."""
        gains, over = self.pack["gains"], []
        for i, x in enumerate(joining[self.pack["room"]:]):
            if i < self.pack["allow"] and gains[x] > self._worth():
                over.append(x)
            else:
                logging.info("Schemacraft: a sliver instead of an identity for "
                             "%+d Craftpower", gains[x])
                self._as_sliver(x)
        self.pack["over"] = len(over)
        self.pack["free"] = min(len(joining), self.pack["room"])    # who take a free place
        self.pack["base"] = v.craftpower_change(frame()) - sum(gains[x] for x in over)

    def on_packopen(self, img):
        cards = v.pack_cards(img)
        for _ in range(8):              # they are dealt one by one
            _wait(0.6)
            img = frame()
            before, cards = cards, v.pack_cards(img)
            if cards and cards == before:
                break
        if not cards or v.scene(img) != "packopen":
            return
        for x, _kind in cards:
            self._choose(x, False)      # left from an earlier try
        if self.pack is None or self.pack["cards"] != cards:
            self._rate(img, cards)      # else: back from the team limit
        gains, swaps = self.pack["gains"], self.pack["swaps"]
        # A pack gives so many identities and so many E.G.O, mostly one of
        # each; Confirm lights up once all are chosen.
        ids, egos = (sorted((x for x, k in cards if k == kind and x in gains),
                            key=lambda x: -gains[x]) for kind in ("id", "ego"))
        joining = []
        for i in range(max(len(ids), len(egos))):
            for got in (ids, egos):
                if i >= len(got):
                    continue
                x = got[i]
                if got is ids and gains[x] <= (self._worth(True) if x in swaps else 0):
                    # The sliver upgrades an identity the team has.
                    logging.info("Schemacraft: the sliver instead of an identity "
                                 "for %+d Craftpower", gains[x])
                    self._as_sliver(x)
                elif got is ids and x not in swaps:
                    joining.append(x)
                self._choose(x)
                if _until(lambda f: v.is_blue_button(f, *CONFIRM_PACK), 1.2) is None:
                    continue            # it wants more cards
                self._settle(joining)
                self.pack["egos"] = sorted(egos[:i + (got is egos)])
                if self._press(CONFIRM_PACK):
                    return              # a full team asks next who has to go
        raise UnknownScreen("no choice of cards lit Confirm")

    def on_event(self, img):
        if self._at_secret():
            self._answer_secret()
            return
        self._answer_event(img)

    def _at_secret(self):
        """The step under way leads to a red question mark."""
        if self.pending is None:
            return False
        c, r = self.board.train
        return self.board.nodes.get((c + self.pending[0], r + self.pending[1])) == v.SECRET

    def _answer_secret(self):
        """Who waits at the end of the run: the usual one, or one of three."""
        down = self.final_boss == 0
        def height():
            bosses, same = v.boss_choices(frame())
            if down:
                return same
            return bosses[self.final_boss - 1] if len(bosses) >= self.final_boss else None

        # The bosses are counted from the top, so for one of them all the way up.
        _scroll_until(down, lambda: down and height() is not None)
        _wait(0.4)
        for _ in range(3):
            y = height()
            if y is None:
                break
            tick = v.boss_confirm(frame(), y)
            if tick:
                logging.info("Schemacraft: final boss, %s", "no change" if down
                             else f"number {self.final_boss}")
                _tap(tick, 2.0, (30, 30))
                return
            _tap((1500, y - 35), 1.0, (160, 20))
        raise UnknownScreen("the final boss could not be chosen")

    def _answer_event(self, img):
        """A gain that costs nothing, else decline: what it costs stays for
        the rest of the run."""
        free, decline, gains = v.event_choices(img)
        if not free and not decline and self.scrolled < EVENT_SCROLLS:
            logging.info("Schemacraft: event, looking for Decline further down")
            self.scrolled += 1
            if self.scrolled == 1:
                win_moveTo(random.randint(1350, 1650), random.randint(300, 600))
            _scroll(True, random.randint(3, 5))
            _wait(randomize_with_profile(0.8))
            return
        if free:
            title, what = free[0], "taking the gain"
        elif decline:
            title, what = decline, "declining"
        elif gains:
            title, what = gains[-1], "no Decline, taking the last choice"
        else:
            return
        titles = gains + ([decline] if decline else [])
        tick = v.event_confirm(img, title, titles)
        if tick is None:
            _tap(title, 0.8, (240, 20))
            tick = v.event_confirm(frame(), title, titles)
        if tick is not None:
            logging.info("Schemacraft: event, %s", what)
            _tap(tick, 2.0, (30, 30))
            self.scrolled = 0

    def on_swap(self, img):
        """The chosen identity (or E.G.O) takes the place of the sinner's
        current one: it was chosen for the Craftpower that adds."""
        logging.info("Schemacraft: replacing the current one")
        _tap(v.find(img, "swap", (980, 750, 220, 110)), 1.5)

    def on_sameslot(self, img):
        """Both E.G.O chosen go to the same place of a sinner: the one that
        adds more Craftpower gets it, the other turns into slivers."""
        egos = self.pack and self.pack.get("egos") or []
        shown = v.slot_choice(img)
        if len(egos) == len(shown):         # in the order they have in the pack
            best = max(range(len(egos)), key=lambda i: self.pack["gains"][egos[i]])
            if not shown[best][1]:
                _tap((shown[best][0], 540), 0.7, (100, 130))
        logging.info("Schemacraft: one of two E.G.O for the same place")
        if not self._press(EQUIP):
            raise UnknownScreen("none of the two E.G.O could be equipped")

    def _pick_losses(self, cards, wanted):
        for card in cards:
            if v.loss_chosen(frame(), card) != (card in wanted):
                _tap(card, 0.6, (100, 130))

    def _remove(self):
        """Press Remove; True when the game took it."""
        button = v.find(frame(), "remove", (960, 930, 180, 80), conf=0.7)
        if button:
            _tap(button, 1.5, (90, 26))
        return _until(lambda f: v.scene(f) != "teamlimit" or None, 2) is not None

    def on_teamlimit(self, img):
        """The team is full. The game shows the Craftpower with the chosen ones
        gone, and that is not just the sum of what it says under each: the few
        weakest are tried, and the best way is taken if it is worth it. If not,
        Cancel, and a sliver instead of an identity."""
        cards = v.team_losses(img)
        if self.pack is None and not self.elite and not self.backed_out:
            self.backed_out = True      # started here: the pack is not known
            _tap((839, 967), 1.5, (90, 26))
            return
        if self.pack or self.elite:
            over = 1 if self.elite else max(1, self.pack["over"])
            base = 0 if self.elite else self.pack["base"]
            ways = []
            for way in itertools.combinations(cards[:max(3, over)], over):
                self._pick_losses(cards, way)
                change = v.limit_change(frame())
                if change is not None:
                    ways.append((change - base, way))
            gain, way = max(ways, key=lambda w: w[0], default=(None, ()))
            logging.info("Schemacraft: team full, %d in for %d out: %s Craftpower",
                         over, over, [g for g, _way in ways])
            if gain is None or gain <= self._worth() * over:
                logging.info("Schemacraft: not worth it, back out")
                if self.elite:
                    self.no_recruit = True
                elif self.pack["over"]:
                    self.pack["allow"] = over - 1
                else:                   # there was no free place after all
                    self.pack["room"] = max(0, self.pack.get("free", self.pack["room"]) - 1)
                    self.full = self.schema
                    self.pack["allow"] = 0
                _tap((839, 967), 1.5, (90, 26))
                return
            self._pick_losses(cards, way)
            if self._remove():
                return
        for count in range(1, len(cards)):
            self._pick_losses(cards, cards[:count])
            if self._remove():
                logging.info("Schemacraft: team full, the %d weakest left it", count)
                return
        raise UnknownScreen("no identity could be removed from the full team")

    def on_forfeit(self, img):
        """Fresh Start over a run in progress: not without the user."""
        logging.info("Schemacraft: a run is in progress, not forfeiting it")
        _tap((760, 768), 1.5)

    def _spend_slivers(self, img):
        """Press a sliver button that is lit; False when there is none left to
        try. Each a few times at most in one Respite."""
        shift = v.respite_shift(img)
        for name, (x, y) in SLIVERS:
            at = x, y + shift
            if self.spent.count(name) < 3 and v.is_lit(img, *at):
                self.spent.append(name)
                logging.info("Schemacraft: spending slivers, %s", name)
                _tap(at, 1.5, (90, 18))
                return True
        return False

    def on_respite(self, img):
        if self._spend_slivers(img):
            return
        for name in ("uptieone", "bonusroll"):
            at = v.find(img, name, (430, 270, 1340, 110))
            if at:
                _tap((at[0], 520), size=(200, 160))
                if self._press(SELECT) or v.scene(frame()) == "unclaimed":
                    return
        raise UnknownScreen("no Respite option could be selected")

    def on_exchange(self, img):
        """Universal E.G.O slivers for identity ones, as many as it goes."""
        if "exchange" in self.spent:
            _tap((1229, 551), 0.6, (36, 36))        # the most
            logging.info("Schemacraft: exchanging the slivers")
            _tap((1107, 708), 1.5, (150, 30))
        else:                           # not asked for by this run: Cancel
            _tap((812, 708), 1.5, (150, 30))

    def on_spend(self, img):
        """The cards the slivers can go to: the first that lights Confirm."""
        for card in v.spend_cards(img):
            _tap(card, 0.7, CARD)
            if self._press(CONFIRM_PACK):
                logging.info("Schemacraft: slivers spent on the card at %d", card[0])
                return
            if v.scene(frame()) != "spend":
                return                  # it was only on its way out
        logging.info("Schemacraft: nothing to spend the slivers on")
        self.spent += [name for name, _at in SLIVERS] * 3
        _tap((1540, 990), 1.5, (90, 26))        # Cancel

    def on_useslivers(self, img):
        """Universal slivers: like the free uptie, of those they are enough for."""
        for x, y, bars in v.uptie_cards(img):
            _tap((x, y), size=CARD)
            if self._press(SELECT):
                logging.info("Schemacraft: slivers spent on an uptie from %d", bars)
                return
            if v.scene(frame()) != "useslivers":
                return
        logging.info("Schemacraft: nobody to uptie with the slivers")
        self.spent += [name for name, _at in SLIVERS] * 3
        _tap((123, 154), 1.5, (50, 26))         # back

    def on_upslivers(self, img):
        """Elite reward: three slivers for one of the team."""
        _wait(1.2)                      # the cards slide in
        for card in v.sliver_cards(frame()):
            _tap(card, 0.7, (120, 130))
            if self._press(CONFIRM_ELITE):
                logging.info("Schemacraft: three slivers for the card at %s", card)
                # It stays for a moment. Clicks on it again would land on the map.
                _until(lambda f: v.scene(f) != "upslivers" or None, 4)
                return
            if v.scene(frame()) != "upslivers":
                return
        raise UnknownScreen("nobody could be given the slivers")

    def on_temptation(self, img):
        """An identity with E.G.O, mostly for rolls. The Craftpower shown does
        not count who has to leave; the team limit tells, and may be backed
        out of."""
        self.elite = True               # the same way back from the team limit
        _wait(1.0)
        roll = A_ROLL if self.schema <= v.FREE_SCHEMAS else A_ROLL_LATE
        found = v.offers(frame())
        left = 99 if self.rolls is None else self.rolls
        worth = sorted(((gain - roll * min(rolls, left)     # those over the limit add levels
                         - A_ROLL_LATE * max(0, rolls - left) - A_FIGHTER * full, x)
                        for x, gain, rolls, full in found
                        if not (full and self.no_recruit)), reverse=True)
        logging.info("Schemacraft: temptation %s", found)
        if not found:
            logging.warning("Schemacraft: no offer could be read, see %s", _keep_picture())
        for value, x in worth:
            if value > A_SLIVER:
                _tap((x, 690), 0.7, (180, 90))
                if self._press(SELECT):
                    logging.info("Schemacraft: taking the offer at %d", x)
                    cost = next(rolls for at, _g, rolls, _f in found if at == x)
                    if self.rolls is not None:      # more than are left: over the limit
                        self.board.over += self.schema * max(0, cost - self.rolls)
                        self.rolls = max(0, self.rolls - cost)
                    return
        _tap((1530, 650), 0.7, (180, 160))
        if not self._press(SELECT):
            raise UnknownScreen("no offer could be chosen")
        logging.info("Schemacraft: declining the offers")

    def on_tutorial(self, img):
        logging.info("Schemacraft: closing a tutorial")
        _tap((143, 70), 2.0, (30, 20))
        _park()

    def on_unclaimed(self, img):
        """Slivers are left over; they are kept, only not spent here."""
        logging.info("Schemacraft: leaving the slivers for later")
        _tap((1108, 689), 1.5, (150, 36))

    def on_respiteup(self, img):
        for x, y, _bars in v.uptie_cards(img):
            _tap((x, y), size=CARD)
            if self._press(SELECT):
                # It stays for a moment, and is not another one to choose from.
                _until(lambda f: v.scene(f) != "respiteup" or None, 4)
                return
            if v.scene(frame()) != "respiteup":
                return                  # it was only on its way out
        raise UnknownScreen("no identity could be uptied")

    def on_schemaclear(self, img):
        self.counted_won = False
        if not self.counted:
            self.counted = True
            logging.info("Schemacraft: schema %d cleared", self.schema)
            self._new_schema(min(5, self.schema + 1))
        # The reward with a pack for a chosen sinner, not the uptie.
        uptie = v.find(img, "uptieclear", (50, 300, 1000, 110))
        order = [(280, 600), (740, 600)]
        if uptie and uptie[0] < 505:
            order.reverse()
        for card in order:
            _tap(card, size=(240, 260))
            if self._press(CONFIRM) or v.scene(frame()) != "schemaclear":
                return
        raise UnknownScreen("no schema reward could be confirmed")

    def on_sinnerpacks(self, img):
        """A sinner who is not on the team while there is a place for one,
        else one who is. The pack opens at the click or with Confirm."""
        ours = [(x - 20, y - 70) for x, y in
                v.find_all(img, "inteam", (170, 300, 1600, 330))]
        others = [(265 + 272 * c, y) for y in (262, 531) for c in range(6)]
        others = [o for o in others if not any(
            abs(o[0] - x) < 90 and abs(o[1] - y) < 90 for x, y in ours)]
        random.shuffle(others)
        free = v.team_room(img, self.schema)
        logging.info("Schemacraft: pack of a sinner, %d free places", free)
        for card in (others[:3] + ours if free else ours + others[:3]):
            _tap(card, size=(80, 70))
            if self._press(CONFIRM) or v.scene(frame()) != "sinnerpacks":
                return
        raise UnknownScreen("no sinner pack could be confirmed")

    def on_elite(self, img):
        self.elite = True
        if _until(lambda f: v.elite_option(f, "decline"), 6) is not None:
            _wait(0.5)                  # they fade in after the title
            img = frame()
        for name in ("recruit", "upgrade", "decline")[self.no_recruit:]:
            at = v.elite_option(img, name)
            if at:
                _tap((at[0], 640), size=(200, 160))
                if self._press(CONFIRM_ELITE):
                    logging.info("Schemacraft: elite reward, %s", name)
                    return
        raise UnknownScreen("no elite reward could be confirmed")


_SCREENS = {
    "drive": Run.on_drive,
    "menu": Run.on_menu,
    "startteam": Run.on_startteam,
    "final": Run.on_final,
    "map": Run.on_map,
    "node": Run.on_node,
    "unreachable": Run.on_unreachable,
    "prebattle": Run.on_prebattle,
    "battle": Run.on_battle,
    "report": Run.on_report,
    "packchoice": Run.on_packchoice,
    "packopen": Run.on_packopen,
    "title": Run.on_title,
    "exchange": Run.on_exchange,
    "spend": Run.on_spend,
    "tutorial": Run.on_tutorial,
    "useslivers": Run.on_useslivers,
    "temptation": Run.on_temptation,
    "upslivers": Run.on_upslivers,
    "event": Run.on_event,
    "unclaimed": Run.on_unclaimed,
    "swap": Run.on_swap,
    "sameslot": Run.on_sameslot,
    "teamlimit": Run.on_teamlimit,
    "forfeit": Run.on_forfeit,
    "respite": Run.on_respite,
    "respiteup": Run.on_respiteup,
    "schemaclear": Run.on_schemaclear,
    "sinnerpacks": Run.on_sinnerpacks,
    "elite": Run.on_elite,
}


def _off_nodes(view, place):
    """A random place on none of the view's nodes: `place` gives one for how
    far it may stray, which is more the longer none is found."""
    for spread in range(25, 225, 5):
        x, y = place(spread)
        if view is None or all(abs(x - a) + abs(y - b) > 115 for a, b in view.at.values()):
            break
    return x, y


def _changes(views):
    """What differs between views of one map, for the log."""
    nodes = {n for w in views for n in w.nodes
             if len({x.nodes.get(n) for x in views}) > 1}
    edges = {e for w in views for e in w.edges if any(e not in x.edges for x in views)}
    return f"nodes {sorted(nodes)}, lines {sorted(sorted(e) for e in edges)}"


def _keep_picture():
    """Save the screen for later; its path."""
    path = os.path.join(debug_dir(), time.strftime("schemacraft_%Y%m%d_%H%M%S.png"))
    try:
        ok, data = cv2.imencode(".png", frame())
        if ok:
            data.tofile(path)       # imwrite cannot write to every path
    except Exception as exc:
        logging.warning("Schemacraft: could not save the screen (%s)", exc)
    return path


def _give_up(why):
    """End the run with a picture of the screen it stopped at."""
    raise UnknownScreen(f"Schemacraft stopped: {why}. The screen was saved to "
                        f"{_keep_picture()}")


def _bridge_hiccup(exc, misses):
    """A command to the mouse device got no answer. Let go of everything and
    go on from the screen as it is, unless that happens again and again."""
    misses[:] = [at for at in misses if time.time() - at < 600] + [time.time()]
    if len(misses) > BRIDGE_LIMIT:
        raise exc
    logging.warning("Schemacraft: the mouse device missed a command (%s), going on", exc)
    _wait(1.0)
    try:
        gui.mouseUp()
    except BridgeError as again:
        logging.warning("Schemacraft: and one more (%s)", again)


def play(run):
    """One run, from wherever the game is, to its results. True when it was
    played to the end, False when the weekly limit is reached."""
    last, same, since = None, 0, time.time()
    known = "battle" if run.pending is not None else None   # started in a node
    unsure = 0                      # times in a row a screen was not mastered
    misses = []                     # when the mouse device did not answer
    while True:
        _wait(0.3)
        if p.LIMBUS_NAME not in (win := gui.getActiveWindowTitle()):
            pause(win)
            last, same, since = None, 0, time.time()
            continue
        img = frame()
        name = v.scene(img)
        if name != last:
            last, same, since = name, 0, time.time()
        if run.finished and name in ("menu", "drive"):
            return True
        if name is None:
            if now.button("Drive") and time.time() - since > 3:
                try:
                    now.button("Drive", click=True)     # from the lobby
                except BridgeError as exc:
                    _bridge_hiccup(exc, misses)
                _wait(2.0)
            # A fight has long animations that hide everything.
            if time.time() - since > (UNKNOWN_IN_FIGHT if known == "battle"
                                      else UNKNOWN_LIMIT):
                _give_up("a screen the bot does not know")
            if known == "battle":
                try:
                    run.speed_up()
                except gui.PauseException as exc:
                    pause(exc.window)
                    last, same, since = None, 0, time.time()
                except BridgeError as exc:
                    _bridge_hiccup(exc, misses)
            continue
        known = name
        if name == "battle":
            if time.time() - since > BATTLE_LIMIT:
                _give_up("a fight that does not end")
        else:
            same += 1
            if same > SAME_LIMIT:
                _give_up(f"no way on from the '{name}' screen")
        tele.action(f"Schemacraft: {name}")
        try:
            _SCREENS[name](run, img)
        except UnknownScreen as exc:
            unsure += 1
            if unsure > 2:
                _give_up(str(exc))
            logging.info("Schemacraft: %s, trying again, see %s", exc, _keep_picture())
            _wait(2.0)              # it may still be coming up
        except gui.PauseException as exc:
            pause(exc.window)       # another window came to the front
            last, same, since = None, 0, time.time()
        except BridgeError as exc:
            _bridge_hiccup(exc, misses)
        else:
            unsure = 0
        if run.limit_hit and name == "menu":
            return False


def grind_schemacraft(count, stop_at_limit=True, final_boss=0):
    for i in range(count):
        tele.run(i + 1, count)
        tele.phase("Schemacraft")
        p.RUN_BATTLES_WON = p.RUN_BATTLES_LOST = 0
        logging.info("Schemacraft: run %d of %d", i + 1, count)
        started = time.time()
        run = Run(stop_at_limit, final_boss)
        if not play(run):
            logging.info("Schemacraft: the weekly pass EXP limit is reached")
            break
        logging.info("Schemacraft: run %d done in %d min", i + 1,
                     (time.time() - started) // 60)
        if run.limit_hit:
            logging.info("Schemacraft: the weekly pass EXP limit is reached")
            break
    if p.ALTF4 and not p.KEEP_GAME_OPEN:
        _wait(8)                # closed right after loading, the game crashes
        close_limbus()
