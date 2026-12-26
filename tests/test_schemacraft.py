# SPDX-License-Identifier: GPL-3.0-or-later
"""Schemacraft: numbers, screens and the route, without the game."""
import json
import os
import random

import cv2
import numpy as np
import pytest

from wbcore import schemacraft as S
from wbcore import schemacraft_vision as v


def _canvas():
    return np.full((1080, 1920, 3), 20, np.uint8)


def _paste(img, name, x, y):
    t = v.template(name)
    img[y:y + t.shape[0], x:x + t.shape[1]] = t


def _write(img, text, x, y, h=28, colour=(255, 120, 90)):
    for ch in text:
        g = cv2.resize(v._gray(v.template("d" + ch)), None, fx=h / 36, fy=h / 36)
        img[y:y + g.shape[0], x:x + g.shape[1]][g > 127] = colour
        x += g.shape[1]


def test_every_digit_is_read_back_at_two_sizes():
    for h in (22, 28):
        for text in ("1234", "5678", "90"):
            img = _canvas()
            _write(img, text, 300, 300, h)
            assert v.read_number(img, (290, 290, 160, 50)) == int(text)


def test_nothing_written_reads_as_none():
    assert v.read_number(_canvas(), (290, 290, 160, 50)) is None


@pytest.mark.parametrize("name, tpl, region", v._SCENES)
def test_each_screen_is_told_by_its_own_title(name, tpl, region):
    img = _canvas()
    _paste(img, tpl, region[0] + 10, region[1] + 8)
    assert v.scene(img) == name
    assert v.scene(_canvas()) is None


@pytest.mark.parametrize("zoom", (1.0, 0.91, 0.8))
def test_the_map_is_read_at_any_zoom(zoom):
    """The larger the schema, the smaller its map is drawn."""
    img, step = _canvas(), round(v.STEP * zoom)
    img[:] = 90
    at = lambda c, r: (900 + c * step, 500 + r * step)
    blue, grey = (240, 117, 95), (84, 76, 76)
    for a, b in (((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (0, -1))):
        cv2.line(img, at(*a), at(*b), blue, 14)
    for node, colour in (((1, 0), blue), ((2, 0), grey), ((0, -1), blue)):
        cv2.circle(img, at(*node), round(55 * zoom), colour, -1)
    train = v.template("train", zoom)
    h, w = train.shape[:2]
    img[500 - h // 2:500 - h // 2 + h, 900 - w // 2:900 - w // 2 + w] = train
    view = v.read_map(img)
    assert view.nodes == {(0, 0): v.TRAIN, (1, 0): v.OPEN, (2, 0): v.WAITING,
                          (0, -1): v.OPEN}
    assert frozenset(((0, 0), (1, 0))) in view.edges
    assert frozenset(((0, 0), (0, -1))) in view.edges


@pytest.fixture(autouse=True)
def _hands_off(monkeypatch):
    """No test moves the real mouse, or leaves pictures behind."""
    monkeypatch.setattr(v, "staggered", lambda _img: 0)
    monkeypatch.setattr(v, "health", lambda _img, read=v.health: (0.6, 0.6) if _img is None else read(_img))
    for name in ("win_moveTo", "win_click", "win_dragTo"):
        monkeypatch.setattr(S, name, lambda *a, **k: None)
    monkeypatch.setattr(S, "_keep_picture", lambda: None)


def _run(monkeypatch, tmp_path, img):
    taps = []
    monkeypatch.setattr(S, "_progress_file", lambda: str(tmp_path / "p.json"))
    monkeypatch.setattr(S, "_tap", lambda point, wait=0, size=None: taps.append(tuple(point)))
    monkeypatch.setattr(S, "frame", lambda: img)
    return S.Run(), taps


def test_a_lost_fight_is_retried_until_retry_does_nothing(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "retry", 1282, 972)
    run, taps = _run(monkeypatch, tmp_path, img)
    for _ in range(3):
        run.on_report(img)
    assert taps[0] == taps[1] == (1321, 988) and taps[2] == S.CONFIRM


def test_a_menu_without_a_run_is_entered(monkeypatch, tmp_path):
    """No Continue and no Fresh Start then, only Enter."""
    img = _canvas()
    _paste(img, "entermode", 1574, 888)
    assert v.scene(img) == "menu"
    run, taps = _run(monkeypatch, tmp_path, img)
    run.on_menu(img)
    assert taps == [(1631, 912)] and run.schema == 1


def test_an_empty_team_is_dealt_and_a_full_one_kept(monkeypatch, tmp_path):
    img = _canvas()
    run, taps = _run(monkeypatch, tmp_path, img)
    run.on_startteam(img)
    run.on_startteam(img)
    assert taps == [(732, 72), S.DEAL_TEAM]
    x, y = S.COMMENCE
    img[y - 30:y + 30, x - 110:x + 110] = (170, 30, 25)
    run.on_startteam(img)
    assert taps[2:] == [S.COMMENCE]


def _map(train, nodes):
    view = v.View({(0, 0): v.TRAIN}, {(0, 0): train})
    for node, state in nodes.items():
        view.nodes[node] = state
        view.at[node] = (train[0] + node[0] * 247, train[1] + node[1] * 247)
    return view


class _DraggedMap:
    """A map that follows the mouse by `follows`, with nodes out of sight."""
    far = {(-4, 0): v.WAITING, (0, -2): v.BOSS, (3, 1): v.WAITING, (0, 1): v.CLEARED}

    def __init__(self, monkeypatch, run, follows):
        self.train, self.follows, self.drags = [960.0, 533.0], follows, 0
        monkeypatch.setattr(S, "win_moveTo", lambda x, y: setattr(self, "start", (x, y)))
        monkeypatch.setattr(S, "win_dragTo", self.drag)
        monkeypatch.setattr(S, "_park", lambda: None)
        monkeypatch.setattr(S, "_keep_picture", lambda: None)
        monkeypatch.setattr(run, "_settled_map", lambda *_: (None, self.view()))
        monkeypatch.setattr(run, "_reset_map", self.reset)

    def reset(self):
        self.train = [960.0, 533.0]

    def drag(self, x, y, duration):
        self.drags += 1
        self.train[0] += (x - self.start[0]) * self.follows[0]
        self.train[1] += (y - self.start[1]) * self.follows[1]

    def view(self):
        x, y = (round(c) for c in self.train)
        if not (300 < x < 1480 and 110 < y < 820):
            return None
        return _map((x, y), {n: s for n, s in self.far.items()
                             if 250 < x + n[0] * 247 < 1520 and 0 < y + n[1] * 247 < 875})


@pytest.mark.parametrize("follows", ((1, 1), (1.47, 0.85), (2.2, 2.2), (0.7, 0.7)))
def test_the_map_is_dragged_about_to_see_all_of_it(monkeypatch, tmp_path, follows):
    run, _taps = _run(monkeypatch, tmp_path, None)
    drawn = _DraggedMap(monkeypatch, run, follows)
    assert run._look_around(drawn.view()) is True
    assert {(0, -2), (3, 1)} <= set(run.board.nodes)
    assert (-4, 0) in run.board.nodes or drawn.train[0] < 1400
    assert drawn.train == [960, 533]
    assert run._look_around(drawn.view()) is False      # once is enough
    run.board.train = (4, 0)
    assert run._look_around(drawn.view()) is False


def test_the_map_is_looked_over_only_when_nothing_is_left(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    drawn = _DraggedMap(monkeypatch, run, (1.47, 0.85))
    drawn.far = {(0, -2): v.BOSS}
    run.schema, run.board.nodes = 1, {(0, 0): v.CLEARED, (1, 0): v.WAITING}
    run.board.edges = {frozenset(((0, 0), (1, 0)))}
    assert run._look_around(drawn.view()) is False      # a node to go to
    run.board.moved((1, 0))
    assert run._look_around(drawn.view()) is True       # the last one: the boss?
    run.board.moved((-1, 0))
    assert run._look_around(drawn.view()) is False      # nothing new since


def test_a_map_that_cannot_be_dragged_is_left_alone(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    drawn = _DraggedMap(monkeypatch, run, (0, 0))
    run._look_around(drawn.view())
    run._look_around(drawn.view())
    assert drawn.drags <= len(S.CORNERS)


def test_a_train_out_of_sight_resets_the_map(monkeypatch, tmp_path):
    """By opening the team menu and closing it again."""
    run, taps = _run(monkeypatch, tmp_path, None)
    now, keys = ["map"], []

    def tap(point, wait=0, size=None):
        taps.append(tuple(point))
        now[0] = None

    def press(key):
        keys.append(key)
        now[0] = "map"
    monkeypatch.setattr(S, "_tap", tap)
    monkeypatch.setattr(S, "_park", lambda: None)
    monkeypatch.setattr(S, "_keep_picture", lambda: None)
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(S, "gui", type("G", (), {"press": staticmethod(press)}))
    monkeypatch.setattr(S, "_until", lambda check, limit: check(None) or None)
    monkeypatch.setattr(S.v, "scene", lambda img: now[0])
    monkeypatch.setattr(run, "_settled_map", lambda *_: (None, None))
    run.on_map(None)
    assert taps == [S.TEAM_MENU] and keys == ["esc"] and now == ["map"]


def test_a_boss_out_of_reach_is_walked_to_not_clicked():
    """The line to the boss was not seen: by way of the node beside it."""
    board = v.Board()
    way = [(0, 0), (1, 0), (2, 0), (2, -1), (2, -2), (1, -2), (0, -2)]
    states = {n: v.CLEARED for n in way[1:]}
    states[-1, -2] = v.BOSS
    edges = {frozenset(e) for e in zip(way, way[1:])}
    been = [(0, 0)]
    while been[-1] != (-1, -2):
        c0, r0 = board.train
        view = _map((900, 500), {(c - c0, r - r0): s for (c, r), s in
                                 {(0, 0): v.CLEARED, **states}.items() if (c, r) != (c0, r0)})
        view.edges = {frozenset((a - c0, b - r0) for a, b in e) for e in edges}
        board.update(view)
        step = board.choose(view, 1, 0, 2)
        board.moved(step)
        been.append(board.train)
        assert len(been) < 6
    assert been == [(0, 0), (2, 0), (2, -2), (0, -2), (-1, -2)]


def test_the_whole_roll_is_used_for_nodes_out_of_sight(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    drawn = _DraggedMap(monkeypatch, run, (1.47, 0.85))
    way = [(0, 0), (0, -1), (0, -2), (-1, -2), (-2, -2)]
    drawn.far = {n: v.CLEARED for n in way[1:-1]}
    drawn.far[way[-1]] = v.BOSS
    run.board.nodes = {(0, 0): v.CLEARED, **drawn.far}
    run.board.edges = {frozenset(e) for e in zip(way, way[1:])}
    view = _map((960, 533), {(0, -1): v.CLEARED})       # all that is in sight
    run.board.complete(view, 3)
    step = run.board.choose(view, 1, 0, 3)
    assert step == (-1, -2)
    x, y = run._in_sight(view, step)
    assert S.IN_SIGHT[1] <= y <= S.IN_SIGHT[3]
    assert abs(drawn.train[0] - 247 - x) < 2 and abs(drawn.train[1] - 494 - y) < 2


@pytest.mark.parametrize("guess", ((960, -120), (900, 30)))
def test_the_train_out_of_sight_is_placed_by_the_cleared_nodes(monkeypatch, guess):
    """Three steps down are more than fit on the screen with the train."""
    known = {(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)}
    marks = [(961, 195), (961, 442), (961, 688)]
    monkeypatch.setattr(v, "_cleared", lambda _img, _scale: marks)
    x, y = v.train_beyond(None, guess, 247, known)
    assert abs(x - 961) < 3 and abs(y + 52) < 3
    marks.append((700, 300))            # not a node of this map
    assert v.train_beyond(None, guess, 247, known) is None


def test_a_node_is_clicked_with_the_train_out_of_sight(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    drawn = _DraggedMap(monkeypatch, run, (1.5, 1.45))
    run.board.nodes = {(0, r): v.CLEARED for r in range(5)}
    view = _map((960, 533), {(0, 1): v.CLEARED})
    monkeypatch.setattr(v, "_cleared", lambda _img, _scale: [
        (960, y) for y in (drawn.train[1] + 247 * r for r in range(5)) if 100 < y < 830])
    x, y = run._in_sight(view, (0, 3))
    assert S.IN_SIGHT[1] <= y <= S.IN_SIGHT[3] and abs(drawn.train[1] + 741 - y) < 3
    assert drawn.train[1] < 110


def test_no_hopping_to_and_fro_when_no_way_is_known():
    """Cleared nodes in a row, the way on not seen: on to the far end, not
    back to where the train came from."""
    board = v.Board()
    line = {(c, 0): v.CLEARED for c in range(5)}
    edges = {frozenset(((c, 0), (c + 1, 0))) for c in range(4)}
    been = []
    for _ in range(3):
        c0 = board.train[0]
        view = _map((900, 500), {(c - c0, 0): s for (c, _r), s in line.items() if c != c0})
        view.edges = {frozenset((a - c0, b) for a, b in e) for e in edges}
        board.update(view)
        step = board.choose(view, 1, 0, 2)
        board.moved(step)
        been.append(board.train[0])
    assert been[:2] == [2, 4]


def test_another_window_only_pauses_the_run(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)

    class Paused(Exception):
        window = "browser"
    screens, paused = iter(("menu", "menu", "drive")), []

    def handler(_run_, _img):
        if not paused:
            raise Paused
        run.finished = True
    monkeypatch.setattr(S, "gui", type("G", (), {
        "PauseException": Paused,
        "getActiveWindowTitle": staticmethod(lambda: "LimbusCompany")}))
    monkeypatch.setattr(S, "pause", paused.append)
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(S.v, "scene", lambda img: next(screens))
    monkeypatch.setitem(S._SCREENS, "menu", handler)
    assert S.play(run) is True and paused == ["browser"]


class _Pack:
    """A pack that wants one identity and one E.G.O."""

    def __init__(self, cards, chosen=()):
        self.cards, self.chosen = cards, set(chosen)
        self.done, self.slivers, self.dealt = None, set(), 0
        self.swaps, self.ids, self.room = (), 1, 0

    def gain(self):
        return sum(self.cards[c][1] for c in self.chosen if c not in self.slivers)

    def tap(self, point, wait=0, size=None):
        x = point[0]
        if tuple(point) == S.CONFIRM_PACK:
            self.done = set(self.chosen)
        elif point[1] == 288:
            card = min(self.cards, key=lambda c: abs(c - x))
            (self.slivers.add if x > card else self.slivers.discard)(card)
        elif x in self.chosen:
            self.chosen.discard(x)
        elif (sum(self.cards[c][0] == self.cards[x][0] for c in self.chosen)
              < (self.ids if self.cards[x][0] == "id" else 1)):
            self.chosen.add(x)          # the others of its kind are dimmed

    def shown(self, _img):
        self.dealt += 1
        return [(x, k) for x, (k, _g) in self.cards.items()][:self.dealt]

    def play(self, monkeypatch, run):
        monkeypatch.setattr(S, "_tap", self.tap)
        monkeypatch.setattr(S, "_wait", lambda s: None)
        monkeypatch.setattr(S, "_until", lambda check, limit: check(None) or None)
        monkeypatch.setattr(S, "frame", lambda: None)
        monkeypatch.setattr(v, "scene", lambda img: "packopen")
        monkeypatch.setattr(v, "pack_cards", self.shown)
        monkeypatch.setattr(v, "card_chosen", lambda img, x: x in self.chosen)
        monkeypatch.setattr(v, "team_room", lambda img, schema: self.room)
        monkeypatch.setattr(v, "card_replaces", lambda img, x: x in self.swaps)
        monkeypatch.setattr(v, "craftpower_change",
                            lambda img: self.gain())
        monkeypatch.setattr(v, "is_blue_button",
                            lambda *_: self.done is None and len(self.chosen) == self.ids + 1)
        run.on_packopen(None)


@pytest.mark.parametrize("chosen", ((), (400,), (650,), (1150,), (650, 900)))
def test_the_best_identity_and_the_best_ego_are_taken(monkeypatch, tmp_path, chosen):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack = _Pack({400: ("id", -7), 650: ("id", 30), 900: ("ego", 0), 1150: ("ego", 7)},
                 chosen)
    pack.play(monkeypatch, run)
    assert pack.done == {650, 1150} and not pack.slivers


@pytest.mark.parametrize("schema, allow, slivers, over", (
    (1, 9, set(), 2), (1, 1, {400}, 1), (1, 0, {400, 650}, 0),
    (2, 9, set(), 2), (3, 9, {400, 650}, 0)))
def test_who_joins_a_full_team_has_to_bring_enough(
        monkeypatch, tmp_path, schema, allow, slivers, over):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack = _Pack({400: ("id", 12), 650: ("id", 14), 900: ("ego", 8)})
    pack.ids, run.schema = 2, schema
    pack.play(monkeypatch, run)
    if allow < 9:                       # back from the team limit
        pack.done, run.pack["allow"] = None, allow
        run.on_packopen(None)
    assert pack.done == {400, 650, 900} and pack.slivers == slivers
    assert run.pack["over"] == over and run.pack["base"] == 8


def test_free_places_are_counted_from_the_bar(monkeypatch, tmp_path):
    img = _canvas()
    for i in range(5):
        img[945:1035, 113 + 261 * i:157 + 261 * i] = 200
    assert v.team_room(img, 1) == 0 and v.team_room(img, 2) == 2
    img[945:1035, 113 + 261 * 5:157 + 261 * 5] = 200
    img[975:1001, 1597:1605] = (250, 120, 100)      # the arrow
    assert v.team_room(img, 2) == 0
    assert v.team_room(img, 3) == 1             # there may be: the game tells


@pytest.mark.parametrize("room, slivers", ((0, {400, 650}), (1, {400}), (2, set())))
def test_a_free_place_is_worth_more_than_a_sliver(monkeypatch, tmp_path, room, slivers):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack = _Pack({400: ("id", 3), 650: ("id", 6), 900: ("ego", 8)})
    pack.ids, pack.room, run.schema = 2, room, 4
    pack.play(monkeypatch, run)
    assert pack.done == {400, 650, 900} and pack.slivers == slivers


def test_a_sliver_rather_than_an_identity_that_weakens(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack = _Pack({400: ("id", -7), 650: ("id", -3), 900: ("ego", 1)})
    pack.play(monkeypatch, run)
    assert pack.done == {650, 900} and pack.slivers == {650}


@pytest.mark.parametrize("schema, gain, sliver", (
    (1, 2, True), (1, 12, False), (2, 12, True), (4, 18, True), (4, 25, False)))
def test_a_small_swap_is_left_for_the_sliver(
        monkeypatch, tmp_path, schema, gain, sliver):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack = _Pack({400: ("id", gain), 650: ("ego", 1)})
    pack.swaps, run.schema = (400,), schema
    pack.play(monkeypatch, run)
    assert pack.done == {400, 650} and bool(pack.slivers) is sliver


def test_a_beaten_boss_is_not_gone_back_to():
    board = v.Board()
    board.update(_map((900, 500), {}))
    board.moved((1, 0))
    view = _map((900, 500), {(-1, 0): v.BOSS, (1, 0): v.OPEN})
    board.update(view)
    assert board.boss() is None and view.nodes[-1, 0] == v.CLEARED


def test_bosses_of_all_schemas_before_are_not_gone_back_to(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    run._new_schema(1)
    for schema, step in ((2, (1, 0)), (3, (2, 0)), (4, (3, 0))):
        run.pending = step              # onto the boss, then the clear screen
        run._new_schema(schema)
    assert run.board.beaten == {(0, 0), (-3, 0), (-5, 0)}
    _schema, board, _pending = S.load_progress()    # also after a restart
    for known in (run.board, board):
        view = _map((900, 500), {(-1, 0): v.CLEARED, (-2, 0): v.CLEARED,
                                 (-3, 0): v.BOSS, (1, 0): v.OPEN})
        view.edges |= {frozenset(((c, 0), (c + 1, 0))) for c in range(-3, 1)}
        known.update(view)
        assert known.boss() is None and known.choose(view, 4, 5, 3) == (1, 0)
    run._new_schema(1)
    assert not run.board.beaten


def test_a_drag_does_not_begin_on_a_node(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    starts = []
    monkeypatch.setattr(S, "win_moveTo", lambda x, y, **k: starts.append((x, y)))
    monkeypatch.setattr(S, "win_dragTo", lambda *a, **k: None)
    monkeypatch.setattr(S, "_park", lambda: None)
    view = _map((900, 500), {(1, 0): v.CLEARED, (-1, 0): v.CLEARED})
    for _ in range(200):
        run._pull(0, 0, view)
    assert all(abs(x - a) + abs(y - b) > 115 for x, y in starts for a, b in view.at.values())


@pytest.mark.parametrize("closes", (True, False))
def test_a_node_out_of_reach_is_closed(monkeypatch, tmp_path, closes):
    img, keys = _canvas(), []
    _paste(img, "rolls", 1660, 790)         # shows through, faint or not
    _paste(img, "unreachable", 1602, 948)
    assert v.scene(img) == "unreachable"
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(S, "_wait", lambda *a: None)
    monkeypatch.setattr(S.gui, "press", keys.append)
    if closes:
        monkeypatch.setattr(S, "frame", _canvas)
    S._SCREENS["unreachable"](run, img)
    (x, y), = taps
    assert abs(x - 960) + abs(y - 540) > 115 and keys == ([] if closes else ["esc"])


@pytest.mark.parametrize("reacts, clicks", ((False, 4), (True, 6)))
def test_a_game_that_takes_no_clicks_is_told(monkeypatch, tmp_path, reacts, clicks):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    let_go, resets = [], []
    monkeypatch.setattr(S.gui, "mouseUp", lambda *a, **k: let_go.append(1))
    monkeypatch.setattr(S.v, "scene", lambda _f: "map")
    monkeypatch.setattr(run, "_reset_map", lambda: resets.append(1) or reacts)
    monkeypatch.setattr(S, "_keep_picture", lambda: "here")
    try:
        for _ in range(6):
            run._not_rolled()
    except S.UnknownScreen as exc:
        assert not reacts and "does not react to clicks" in str(exc)
    assert len(let_go) == clicks and len(resets) == clicks - 1


def test_no_more_cards_are_clicked_once_the_slivers_are_given(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, _canvas())      # the map came up
    monkeypatch.setattr(S, "_wait", lambda *a: None)
    monkeypatch.setattr(S.v, "sliver_cards", lambda _f: [(300, 400), (600, 400), (900, 400)])
    monkeypatch.setattr(run, "_press", lambda *_: False)
    run.on_upslivers(_canvas())
    assert taps == [(300, 400)]


@pytest.mark.parametrize("costs, tap", (((201, 412), (1430, 523)), ((201,), (1430, 311))))
def test_an_event_is_declined_unless_a_gain_is_free(monkeypatch, tmp_path, costs, tap):
    img = _canvas()
    for y in (133, 344):
        _paste(img, "acquire", 1240, y)
    for y in costs:
        _paste(img, "consequence", 1198, y)
    _paste(img, "evdecline", 1304, 555)
    assert v.scene(img) == "event"
    run, taps = _run(monkeypatch, tmp_path, img)
    run.on_event(img)
    assert taps[0][0] == tap[0] and abs(taps[0][1] - tap[1]) < 12


def test_only_the_wanted_choice_is_confirmed(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "acquire", 1161, 133)               # a costly one is chosen
    _paste(img, "consequence", 1119 + 5, 201)
    _paste(img, "evconfirm", 1698, 180)
    _paste(img, "evdecline", 1304, 555)
    run, taps = _run(monkeypatch, tmp_path, img)
    run.on_event(img)
    assert [abs(y - 523) < 12 for _x, y in taps] == [True]
    img[:] = _canvas()
    _paste(img, "evdecline", 1225, 555)             # now Decline is
    _paste(img, "evconfirm", 1698, 559)
    run.on_event(img)
    assert taps[1:] == [(1733, 619)]


def test_decline_is_scrolled_to_when_it_is_not_in_sight(monkeypatch, tmp_path):
    img, scrolls = _canvas(), []
    _paste(img, "acquire", 1240, 733)       # its price may be out of sight
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(S, "win_moveTo", lambda *a, **k: None)
    monkeypatch.setattr(S, "_wait", lambda *a: None)
    monkeypatch.setattr(S.gui, "scroll", scrolls.append)
    run.on_event(img)
    assert not taps and 3 <= len(scrolls) <= 5 and set(scrolls) == {-1}
    scrolls.clear()
    _paste(img, "consequence", 1198, 780)
    _paste(img, "evdecline", 1304, 810)
    run.on_event(img)
    assert not scrolls and abs(taps[0][1] - 778) < 12


class _Limit:
    """The team limit screen; the game's total is not the plain sum."""

    def __init__(self, monkeypatch, run, totals, need=1, chosen=()):
        self.cards = [(100 * i, 439) for i in range(5)]
        self.chosen = {self.cards[i] for i in chosen}
        self.gone, self.cancelled = None, False

        def tap(point, wait=0, size=None):
            if point in self.cards:
                self.chosen.symmetric_difference_update({point})
            elif point == (839, 967):
                self.cancelled = True
            elif len(self.chosen) == need:
                self.gone = tuple(sorted(self.cards.index(c) for c in self.chosen))
        monkeypatch.setattr(S, "_tap", tap)
        monkeypatch.setattr(S, "_until", lambda check, limit: check(None) or None)
        monkeypatch.setattr(v, "team_losses", lambda _img: self.cards)
        monkeypatch.setattr(v, "find", lambda *a, **k: (1066, 967))
        monkeypatch.setattr(v, "loss_chosen", lambda _img, card: card in self.chosen)
        monkeypatch.setattr(v, "scene", lambda _img: "map" if self.gone else "teamlimit")
        monkeypatch.setattr(v, "limit_change", lambda _img: totals.get(
            tuple(sorted(self.cards.index(c) for c in self.chosen))))


def test_the_best_way_out_is_taken_not_the_two_weakest(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    run.schema, run.pack = 1, {"over": 2, "base": 5, "allow": 9, "room": 0}
    limit = _Limit(monkeypatch, run, {(0, 1): 14, (0, 2): 18, (1, 2): 9}, 2, chosen=(4,))
    run.on_teamlimit(None)
    assert limit.gone == (0, 2) and not limit.cancelled


@pytest.mark.parametrize("over, room, after", ((2, 0, (0, 1)), (1, 0, (0, 0)), (0, 2, (1, 0))))
def test_a_losing_choice_is_backed_out_of(monkeypatch, tmp_path, over, room, after):
    run, _taps = _run(monkeypatch, tmp_path, None)
    run.schema, run.pack = 1, {"over": over, "base": 0, "allow": 9, "room": room}
    limit = _Limit(monkeypatch, run, {(0, 1): -16, (0, 2): -12, (1, 2): -20, (0,): 3, (1,): 5})
    run.on_teamlimit(None)
    assert limit.cancelled and not limit.gone
    assert (run.pack["room"], run.pack["allow"]) == after


def test_an_elite_recruit_that_is_not_worth_it_is_an_upgrade(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    limit = _Limit(monkeypatch, run, {(0,): 2, (1,): 4, (2,): -9})
    run.elite, run.schema = True, 2
    run.on_teamlimit(None)
    assert limit.cancelled and run.no_recruit


def test_a_limit_the_bot_is_started_at_goes_back_to_the_pack_once(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    limit = _Limit(monkeypatch, run, {}, need=2)
    run.on_teamlimit(None)
    assert limit.cancelled and not limit.gone
    run.on_teamlimit(None)              # still not known: the weakest go
    assert limit.gone == (0, 1)


def test_leftover_slivers_do_not_stop_the_respite(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "uptieone", 1000, 300)
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(run, "_press", lambda *_: _paste(img, "unclaimed", 722, 370))
    run.on_respite(img.copy())
    assert len(taps) == 1 and v.scene(img) == "unclaimed"
    run.on_unclaimed(img)
    assert taps[1] == (1108, 689)


def _fight(ready):
    """Two fighters; `ready` has the (fighter, slot) with a coloured frame."""
    img = _canvas()
    for i, left in enumerate((650, 969)):
        img[893:907, left + 98:left + 114] = (0, 200, 255)
        cv2.circle(img, (left + 261, 1018), 13, (220, 130, 20), -1)
        for slot in range(2):
            x = left + 72 + 53 * slot
            colour = (30, 200, 30) if (i, slot) in ready else (90, 90, 90)
            cv2.rectangle(img, (x, 888), (x + 49, 1004), colour, 3)
    return img


def test_ego_is_queued_in_hard_fights_only(monkeypatch, tmp_path):
    img = _fight({(0, 0), (0, 1), (1, 1)})
    assert [(x, s) for x, _y, s in v.ego_ready(img)] == [(747, 0), (800, 1), (1119, 1)]
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(S, "win_moveTo", lambda *a, **k: None)
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    run.kind = "fight"
    run._use_ego(img)
    assert not taps
    run.kind = "boss"
    run._use_ego(img)
    run._use_ego(img)                   # the next round only after a while
    run.next_ego = 0
    run._use_ego(img)                   # both may still wait in the queue
    assert sorted(taps) == [(800, 950), (1119, 950)]    # one for each fighter
    run.next_ego, run.queued = 0, {k: 0 for k in run.queued}
    run._use_ego(img)
    assert len(taps) == 4


def test_the_mouse_is_held_only_while_the_animation_plays(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    held, scenes = [], [None, None, "battle"]
    monkeypatch.setattr(S, "win_moveTo", lambda *a, **k: None)
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(v, "scene", lambda _img: scenes.pop(0))
    monkeypatch.setattr(S.gui, "mouseDown", lambda: held.append("down"))
    monkeypatch.setattr(S.gui, "mouseUp", lambda: held.append("up"))
    assert run.speed_up() is False and not held
    run.used_ego = S.time.time()
    assert run.speed_up() is True and held == ["down", "up"] and not scenes


@pytest.mark.parametrize("failed", (True, False))
def test_the_last_try_counts_as_lost_when_the_run_failed(monkeypatch, tmp_path, failed):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    monkeypatch.setattr(S.p, "RUN_BATTLES_WON", 3, raising=False)
    monkeypatch.setattr(S.p, "RUN_BATTLES_LOST", 2, raising=False)
    run.on_report(_canvas())
    run.on_report(_canvas())
    results = _canvas()
    if failed:
        _paste(results, "failed", 143, 122)
    run.on_final(results)
    run.on_final(results)
    assert (S.p.RUN_BATTLES_WON, S.p.RUN_BATTLES_LOST) == ((3, 3) if failed else (4, 2))


@pytest.mark.parametrize("keep", (False, True))
def test_the_game_is_closed_a_while_after_the_run(monkeypatch, keep):
    done = []
    monkeypatch.setattr(S, "play", lambda run: True)
    monkeypatch.setattr(S, "_wait", done.append)
    monkeypatch.setattr(S, "close_limbus", lambda: done.append("closed"))
    monkeypatch.setattr(S.p, "ALTF4", True)
    monkeypatch.setattr(S.p, "KEEP_GAME_OPEN", keep)
    S.grind_schemacraft(1)
    assert done == ([] if keep else [8, "closed"])


def test_the_title_screen_is_left(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "title", 846, 816)
    assert v.scene(img) == "title"
    run, taps = _run(monkeypatch, tmp_path, img)
    run.on_title(img)
    assert taps == [(960, 834)]


def test_lit_sliver_buttons_are_pressed_before_the_respite_ends(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "uptieone", 1000, 300)
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(run, "_press", lambda *_: True)
    cv2.rectangle(img, (345, 755), (600, 805), (150, 20, 10), -1)       # uptie
    run.on_respite(img)
    assert taps == [(474, 780)]
    cv2.rectangle(img, (345, 755), (600, 805), (40, 38, 38), -1)
    run.on_respite(img)
    assert len(taps) == 2 and taps[1][1] == 520


def test_slivers_go_to_the_first_card_that_can_be_confirmed(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "spendall", 222, 180)
    for x in (588, 818):
        img[180:300, x - 95:x + 20] = 200
    _paste(img, "teth", 859, 184)
    assert v.scene(img) == "spend" and v.spend_cards(img) == [(818, 310), (588, 310)]
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(run, "_press", lambda *_: len(taps) == 2)
    run.on_spend(img)
    assert taps == [(818, 310), (588, 310)] and not run.spent
    monkeypatch.setattr(run, "_press", lambda *_: False)
    run.on_spend(img)
    assert taps[-1] == (1540, 990) and len(run.spent) == 9


def test_a_run_in_progress_is_not_forfeited(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, _canvas())
    run.on_forfeit(_canvas())
    assert taps == [(760, 768)]         # Cancel


def test_clicks_and_waits_vary_like_the_other_modes(monkeypatch):
    sizes, waits = [], []
    monkeypatch.setattr(S, "win_click", lambda x, y, tsize: sizes.append(tsize))
    monkeypatch.setattr(S, "_wait", waits.append)
    for _ in range(20):
        S._tap((500, 500), 1.0)
    assert set(sizes) == {S.BUTTON} and len(set(waits)) > 15
    assert all(0.8 < w < 1.4 for w in waits)


def test_the_cursor_is_parked_somewhere_else_each_time(monkeypatch):
    at = []
    monkeypatch.setattr(S, "win_get_position", lambda: (300, 300))
    monkeypatch.setattr(S, "win_moveTo", lambda x, y: at.append((x, y)))
    for _ in range(20):
        S._park()
    assert len(set(at)) > 15
    assert all(S.PARK[0] <= x <= S.PARK[2] and S.PARK[1] <= y <= S.PARK[3] for x, y in at)


# --- the route -----------------------------------------------------
class Game:
    """A map with a boss at the far end. Shows what is within three steps."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.pos, self.nodes, self.edges = (0, 0), {(0, 0): "done"}, set()
        while len(self.nodes) < 7:
            c, r = rng.choice(list(self.nodes))
            n = rng.choice([(c - 1, r), (c + 1, r), (c, r + 1), (c, r - 1)])
            self.nodes.setdefault(n, "fight")
            self.edges.add(frozenset(((c, r), n)))
        far = max(self._dist(self.pos).items(), key=lambda i: i[1])[0]
        self.boss = next(n for n in ((far[0] - 1, far[1]), (far[0] + 1, far[1]),
                                     (far[0], far[1] - 1), (far[0], far[1] + 1))
                         if n not in self.nodes)
        self.nodes[self.boss] = "boss"
        self.edges.add(frozenset((far, self.boss)))
        self.rng = rng

    def _dist(self, start):
        d, q = {start: 0}, [start]
        for n in q:
            for e in self.edges:
                if n in e:
                    o = next(iter(e - {n}))
                    if o not in d:
                        d[o] = d[n] + 1
                        q.append(o)
        return d

    def view(self, die):
        d = self._dist(self.pos)
        rel = lambda n: (n[0] - self.pos[0], n[1] - self.pos[1])
        out = v.View({(0, 0): v.TRAIN})
        for n, s in self.nodes.items():
            if n != self.pos and d[n] <= 3:
                out.nodes[rel(n)] = (v.BOSS if s == "boss" else v.CLEARED if s == "done"
                                     else v.OPEN if d[n] <= die else v.WAITING)
        for e in self.edges:
            a, b = (rel(n) for n in e)
            if a in out.nodes and b in out.nodes:
                out.edges.add(frozenset((a, b)))
        return out


def _play(seed, schema, rolls=5):
    game, board, moves = Game(seed), v.Board(), 0
    while True:
        moves += 1
        assert moves < 60, "walking in circles"
        die = game.rng.randint(1, 3)
        board.over += schema * (rolls == 0)
        rolls = max(0, rolls - 1)
        view = game.view(die)
        board.update(view)
        step = board.choose(view, schema, rolls, die)
        assert step is not None
        target = (game.pos[0] + step[0], game.pos[1] + step[1])
        if game._dist(game.pos)[target] > die:
            assert target == game.boss      # not in reach yet: the bot must wait
            continue
        board.moved(step)
        game.pos = target
        if target == game.boss:
            return moves, sum(s == "fight" for s in game.nodes.values())
        game.nodes[target] = "done"


@pytest.mark.parametrize("schema, all_done", ((1, 145), (2, 120), (3, 90)))
def test_the_first_schemas_are_cleared_unless_the_boss_gets_too_strong(schema, all_done):
    """Five rolls for six fights and a boss, on 150 maps."""
    played = [_play(seed, schema) for seed in range(150)]
    levels = [schema * max(0, moves - 5) for moves, _left in played]
    assert max(levels) <= v.OVER[schema] + 2 * schema
    assert sum(left == 0 for _m, left in played) >= all_done


def test_rolls_are_told_from_the_distance():
    assert [round(v._rolls_for(n), 2) for n in range(5)] == [0, 1, 1.33, 1.78, 2.37]


@pytest.mark.parametrize("rolls, over, step", (
    (1, 0, (0, 2)), (0, 0, (0, -1)), (0, 2, (0, -1))))
def test_a_branch_far_behind_is_left_when_it_costs_too_much(monkeypatch, rolls, over, step):
    """Beside the boss. There and back is 3.4 rolls after this one."""
    monkeypatch.setitem(v.OVER, 1, 3)
    way = [(0, 0), (0, -1), (0, -2), (0, -3), (0, -4)]
    board = v.Board()
    board.nodes = {n: v.CLEARED for n in way}
    board.nodes.update({(0, -5): v.BOSS, (1, -2): v.WAITING})
    board.edges = {frozenset(e) for e in zip(way, way[1:] + [(0, -5)])}
    board.edges.add(frozenset(((0, -2), (1, -2))))
    board.train, board.over = (0, -4), over
    view = _map((960, 533), {(0, 1): v.CLEARED, (0, 2): v.CLEARED, (0, -1): v.BOSS})
    assert board.choose(view, 1, rolls, 2) == step


def test_later_schemas_mostly_keep_to_the_rolls():
    """Five rolls. The boss can be up to seven steps away and is not seen
    from the start, so a few maps cannot be done within them."""
    moves = [_play(seed, 5)[0] for seed in range(150)]
    assert sum(m > 5 for m in moves) < 15, moves


@pytest.mark.parametrize("rolls, die, step", (
    (5, 1, (-1, 0)),        # one more to the elite, four from there to the boss
    (4, 1, (1, 0)),         # one short: to the boss, by way of the fight
    (4, 2, (-2, 0)),        # the roll gets to it
    (3, 2, (2, 0)),
    (0, 3, (2, 0)),
    (None, 2, (2, 0)),
))
def test_later_an_elite_is_taken_only_with_rolls_to_spare(rolls, die, step):
    """elite - fight - train - fight - boss"""
    kinds = {(-2, 0): "elite"}
    line = [(c, 0) for c in range(-2, 3)]
    state = lambda c: v.TRAIN if c == 0 else v.BOSS if c == 2 else \
        v.OPEN if abs(c) <= die else v.WAITING
    view = v.View({n: state(n[0]) for n in line}, kinds=kinds,
                  edges={frozenset(p) for p in zip(line, line[1:])})
    board = v.Board()
    board.update(view)
    assert board.choose(view, 4, rolls, die) == step


def test_a_card_that_only_glows_is_not_chosen():
    img = _canvas()
    for left in (1488 - 124, 1488 + 106):
        img[340:740, left:left + 18] = (255, 90, 60)
    assert v.card_chosen(img, 1488)
    _paste(img, "noneyet", 204, 889)
    assert not v.card_chosen(img, 1488)


def test_every_screen_has_its_handler():
    assert {name for name, _t, _r in v._SCENES} == set(S._SCREENS)


# --- the window ----------------------------------------------------
def test_the_run_config_carries_the_page():
    from gui_v2.run_config import build_schemacraft_run
    count, teams, settings, hard = build_schemacraft_run(
        {"runs": 3, "weekly_stop": False}, {})
    assert (count, teams, hard) == (3, {}, False)
    assert settings["run_script"] == "schemacraft"
    assert settings["schemacraft_weekly"] is False
    assert settings["schemacraft_boss"] == 0
    for boss, kept in ((2, 2), (7, 0), ("x", 0)):
        assert build_schemacraft_run({"final_boss": boss}, {})[2]["schemacraft_boss"] == kept


def test_progress_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_progress_file", lambda: str(tmp_path / "c" / "p.json"))
    assert S.load_progress() == (1, None, None)
    board = v.Board()
    board.update(v.View({(0, 0): v.TRAIN, (1, 0): v.OPEN, (2, 0): v.BOSS},
                        edges={frozenset(((0, 0), (1, 0)))}, ends={(0, 1)}))
    board.nothing.add((0, 1))
    board.elites.add((1, 0))
    board.rests.add((0, 1))
    S.save_progress(4, board, (1, 0))
    schema, again, pending = S.load_progress()
    assert (schema, pending) == (4, (1, 0)) and vars(again) == vars(board)


def test_a_kept_map_is_used_only_where_it_fits(monkeypatch, tmp_path):
    kept = v.Board()
    kept.update(v.View({(0, 0): v.TRAIN, (1, 0): v.OPEN, (1, 1): v.OPEN}))
    after = v.View({(0, 0): v.TRAIN, (-1, 0): v.CLEARED, (0, 1): v.OPEN})
    other = v.View({(0, 0): v.TRAIN, (1, 0): v.CLEARED, (0, 1): v.CLEARED})
    for view, pending, partial in ((after, (1, 0), False), (other, None, True)):
        run, _taps = _run(monkeypatch, tmp_path, None)
        run.board, run.pending, run.loaded = v.Board.from_dict(kept.to_dict()), (1, 0), True
        run._check_loaded(view)
        assert (run.pending, run.board.partial, run.loaded) == (pending, partial, False)


def test_a_linear_map_is_not_looked_around(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    run.board, looks = v.Board(), []
    view = v.View({(0, 0): v.TRAIN, (-1, 0): v.CLEARED, (0, 1): v.BOSS},
                  {(0, 0): (900, 500)})
    run.board.update(view)
    monkeypatch.setattr(run, "_look_at_ends", looks.append)
    assert run._look_around(view) is False and not looks
    run.board.ends.add((0, -1))             # a line leads out of sight
    assert run._look_around(view) is True and looks == [view]


@pytest.mark.parametrize("free, on_team", ((0, True), (2, False)))
def test_a_sinner_pack_that_opens_at_the_click(monkeypatch, tmp_path, free, on_team):
    run, taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(v, "find_all", lambda *a, **k: [(285, 332), (557, 601)])
    monkeypatch.setattr(v, "team_room", lambda *_: free)
    monkeypatch.setattr(v, "scene", lambda _img: "packopen")
    monkeypatch.setattr(run, "_press", lambda *_: False)
    run.on_sinnerpacks(None)
    assert len(taps) == 1
    assert (taps[0] in ((265, 262), (537, 531))) == on_team


def test_a_small_eight_is_not_a_nought():
    ring = np.zeros((16, 7), np.uint8)
    cv2.rectangle(ring, (0, 0), (6, 15), 255, 2)
    assert v._digit(ring)[0] == "0"
    ring[7:9] = 255
    assert v._digit(ring)[0] == "8"


def test_a_confirm_that_lights_up_late_still_settles_who_joins(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    pack, looks = _Pack({400: ("id", 7), 900: ("ego", 8)}), []
    run.schema, run.full = 3, 3
    lit = lambda *_: pack.done is None and len(pack.chosen) == 2 and (
        looks.append(1) or len(looks) > 2)

    def until(check, limit):
        return next((True for _ in range(4) if check(None)), None)
    real = monkeypatch.setattr

    def patched(where, name, value, *rest, **kw):
        value = lit if name == "is_blue_button" else until if name == "_until" else value
        real(where, name, value, *rest, **kw)
    pack.play(type("M", (), {"setattr": staticmethod(patched)}), run)
    assert pack.done == {400, 900} and pack.slivers == {400}


@pytest.mark.parametrize("slow, clicks", ((0, 1), (2, 1), (99, 3)))
def test_a_slow_card_is_not_clicked_twice(monkeypatch, tmp_path, slow, clicks):
    run, taps = _run(monkeypatch, tmp_path, None)
    looks = []

    def chosen(_img, _x):
        looks.append(len(taps))
        return looks.count(1) > slow        # so many looks after the click
    monkeypatch.setattr(v, "card_chosen", chosen)
    monkeypatch.setattr(S, "_park", lambda: None)
    monkeypatch.setattr(S, "_keep_picture", lambda: None)
    monkeypatch.setattr(S, "_until", lambda check, limit: check(None) or check(None))
    assert run._choose(400) is (slow < 99) and len(taps) == clicks


def test_universal_slivers_uptie_someone_or_nobody(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "useslivers", 290, 130)
    assert v.scene(img) == "useslivers"
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(v, "uptie_cards", lambda _img: [(293, 345, 2), (562, 620, 1)])
    monkeypatch.setattr(run, "_press", lambda *_: len(taps) == 2)
    run.on_useslivers(img)
    assert taps == [(293, 345), (562, 620)] and not run.spent
    monkeypatch.setattr(run, "_press", lambda *_: False)
    run.on_useslivers(img)
    assert taps[-1] == (123, 154) and len(run.spent) == 9


@pytest.mark.parametrize("boss, y", ((0, 838), (1, 222), (3, 681)))
def test_the_final_boss_is_the_one_that_was_set(monkeypatch, tmp_path, boss, y):
    run, taps = _run(monkeypatch, tmp_path, None)
    run.final_boss, run.pending = boss, (1, 0)
    run.board.nodes = {(1, 0): v.SECRET}
    rolls = []
    monkeypatch.setattr(S, "gui", type("G", (), {"scroll": staticmethod(rolls.append)}))
    monkeypatch.setattr(S, "win_moveTo", lambda *a: None)
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(S, "frame", _canvas)
    monkeypatch.setattr(v, "boss_choices", lambda _img: ([222, 467, 681], 838))
    monkeypatch.setattr(v, "boss_confirm", lambda _img, at: taps and (1733, at - 20) or None)
    run.on_event(None)
    assert taps == [(1500, y - 35), (1733, y - 20)]
    assert all((roll < 0) == (boss == 0) for roll in rolls)


@pytest.mark.parametrize("lower", (0, 17))
@pytest.mark.parametrize("sign, gain", (("plus", 27), ("minus", -27)))
def test_the_sign_of_an_offer(sign, gain, lower):
    img = _canvas()
    blue = (255, 140, 107)
    for i, d in enumerate("27"):
        glyph = v._gray(v.template(f"t{d}"))
        glyph = cv2.resize(glyph, None, fx=16 / 36, fy=16 / 36, interpolation=cv2.INTER_AREA)
        area = img[774:774 + glyph.shape[0], 838 + 12 * i:838 + 12 * i + glyph.shape[1]]
        area[glyph > 90] = blue
    img[783:785, 825:836] = blue            # wider than high, as in the game
    if sign == "plus":
        img[779:789, 830:832] = blue
    img = np.roll(img, lower, axis=0)       # where the update of 24 Dec 2026 put it
    assert v.offers(img) == [(787, gain, 0, False)]


@pytest.mark.parametrize("no_recruit, offers, taken", (
    (False, [(415, 43, 2, True), (787, 27, 1, False), (1158, 17, 0, True)], 787),
    (False, [(415, 60, 2, True), (787, 27, 1, False)], 415),
    (True, [(415, 60, 2, True), (787, 27, 1, False)], 787),
    (False, [(415, 12, 1, False)], 1530), (False, [], 1530)))
def test_a_temptation_is_weighed(monkeypatch, tmp_path, no_recruit, offers, taken):
    run, taps = _run(monkeypatch, tmp_path, None)
    run.schema, run.no_recruit = 3, no_recruit
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(v, "offers", lambda _img: offers)
    monkeypatch.setattr(run, "_press", lambda *_: True)
    run.on_temptation(None)
    assert [x for x, _y in taps] == [taken]


def test_seven_fighters_are_drawn_smaller():
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    lefts = [int(835 + i * 268.7) for i in range(-3, 4)]
    for x in lefts:
        hsv[919:933, x + 81:x + 103] = (20, 200, 200)
    assert v._fighters(hsv) == (lefts, 0.857)
    x = lefts[2]                                # one with an E.G.O ready
    hsv[930:1011, x + 62:x + 64] = hsv[930:1011, x + 104:x + 106] = (110, 200, 200)
    hsv[1018:1035, x + 214:x + 233] = (105, 200, 200)
    assert v.ego_ready(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)) == [(x + 83, 969, 0)]


def test_eight_fighters_are_drawn_smaller_still():
    lefts = [25 + 235 * i for i in range(8)]
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    for x in lefts:
        hsv[936:950, x + 71:x + 91] = (20, 200, 200)        # gold tier mark
    x = lefts[6]
    hsv[1025:1041, x + 190:x + 207] = (105, 220, 200)       # sanity above 0
    for side in (x + 55, x + 92):
        hsv[940:1025, side - 2:side + 3] = (110, 200, 200)
    assert v._fighters(hsv) == (lefts, 0.76)
    assert v.ego_ready(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)) == [(x + 74, 981, 0)]



def test_the_slivers_go_to_who_has_most(monkeypatch, tmp_path):
    img = _canvas()
    _paste(img, "upslivers", 440, 158)
    for i, have, three, drop in ((0, 0, True, 0), (1, 1, False, 22), (2, 1, True, 0)):
        x = 256 + 281 * i
        img[300 + drop:420 + drop, x - 90:x + 90:2] = 120
        _paste(img, f"d{have}", x - 12, 452 + drop)
        if three:
            img[275 + drop:305 + drop, x - 58:x - 36] = (0, 160, 255)
    assert v.scene(img) == "upslivers"
    assert v.sliver_cards(img) == [(818, 405), (537, 405), (256, 405)]
    run, taps = _run(monkeypatch, tmp_path, img)
    monkeypatch.setattr(run, "_press", lambda *_: True)
    run.on_upslivers(img)
    assert taps == [(818, 405)]


def test_elite_cards_are_waited_for(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, None)
    looks = []

    def until(check, limit):
        for _ in range(5):
            looks.append(1)
            if check(None):
                return True
    monkeypatch.setattr(S, "_until", until)
    monkeypatch.setattr(v, "find", lambda _f, name, *a, **k: (
        {"recruit": (760, 308), "upgrade": (1229, 309), "decline": (1697, 308)}[name]
        if len(looks) > 2 else None))
    monkeypatch.setattr(run, "_press", lambda *_: True)
    run.on_elite(None)
    assert taps == [(760, 640)]


@pytest.mark.parametrize("fails, ends", ((2, False), (3, True)))
def test_an_unclear_screen_is_tried_again(monkeypatch, tmp_path, fails, ends):
    run, _taps = _run(monkeypatch, tmp_path, None)
    tries = []

    def elite(run, _img):
        tries.append(1)
        if len(tries) <= fails:
            raise S.UnknownScreen("not yet")
        run.finished = True
    monkeypatch.setattr(S.gui, "getActiveWindowTitle", lambda: S.p.LIMBUS_NAME)
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setitem(S._SCREENS, "elite", elite)
    monkeypatch.setattr(v, "scene", lambda _img: "menu" if run.finished else "elite")

    def give_up(why):
        raise S.UnknownScreen(why)
    monkeypatch.setattr(S, "_give_up", give_up)
    if ends:
        with pytest.raises(S.UnknownScreen):
            S.play(run)
    else:
        assert S.play(run) is True


def test_a_line_to_nothing_is_looked_at_once(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    run.board = v.Board()
    view = v.View({(0, 0): v.TRAIN, (0, 1): v.BOSS}, {(0, 0): (900, 500)}, ends={(1, 0)})
    run.board.update(view)
    monkeypatch.setattr(run, "_in_sight", lambda *_: (1, 1))
    monkeypatch.setattr(run, "_settled_map", lambda *_: (None, view))
    monkeypatch.setattr(run, "_reset_map", lambda: None)
    run._look_at_ends(view)
    assert run.board.unseen() == [] and run.board.nothing == {(1, 0)}


@pytest.mark.parametrize("disc, usable", (
    ((105, 220, 200), True),        # 45
    ((105, 90, 150), True),         # 12: pale
    ((0, 0, 150), True),            # 0: grey
    ((178, 220, 200), False),       # -20: red
))
def test_ego_is_used_unless_the_sanity_is_below_zero(disc, usable):
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    x = 810
    hsv[892:908, x + 95:x + 119] = (20, 200, 200)           # gold tier mark
    for side in (x + 72, x + 121):
        hsv[900:1005, side - 2:side + 3] = (110, 200, 200)
    hsv[1008:1028, x + 250:x + 272] = disc
    assert bool(v.ego_ready(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))) is usable


@pytest.mark.parametrize("ours, theirs, losing", (
    (0.9, 1.0, False), (0.4, 0.9, True), (0.2, 0.18, True), (0.4, 0.2, False), (0, 0, False)))
def test_a_losing_fight_shows_in_the_bars(ours, theirs, losing):
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    hsv[845:861, 882 - int(700 * ours):882] = (75, 200, 150)
    hsv[845:861, 1032:1032 + int(700 * theirs)] = (0, 200, 150)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert v.health(img) == pytest.approx((ours, theirs), abs=0.01)
    assert v.losing(img) is losing


def test_ego_is_risked_when_a_fight_is_being_lost(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, None)
    run.kind, seen = "fight", []
    monkeypatch.setattr(v, "losing", lambda _img: True)
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    monkeypatch.setattr(v, "ego_ready", lambda _img, any_cost, _c: seen.append(any_cost) or [(747, 950, 0)])
    run._use_ego(None)
    assert not taps                     # not on one look
    run._use_ego(None)
    assert taps == [(747, 950)] and all(seen)


@pytest.mark.parametrize("scene, waits", (("battle", True), (None, False)))
def test_a_round_of_ego_cut_short_goes_on_after_the_animation(monkeypatch, tmp_path, scene, waits):
    run, taps = _run(monkeypatch, tmp_path, None)
    run.kind = "elite"
    monkeypatch.setattr(v, "losing", lambda _img: False)
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "scene", lambda _img: scene)
    monkeypatch.setattr(v, "ego_ready", lambda *_: [(124, 950, 0), (750, 950, 0)])
    run._use_ego(None)
    assert len(taps) == (2 if waits else 1)
    assert (run.next_ego > S.time.time() + 1) is waits


@pytest.mark.parametrize("asked, clicks", ((True, [(1229, 551), (1107, 708)]),
                                           (False, [(812, 708)])))
def test_the_exchange_is_confirmed_when_it_was_asked_for(monkeypatch, tmp_path, asked, clicks):
    img = _canvas()
    _paste(img, "exchange", 834, 306)
    _paste(img, "respite", 80, 180)         # still there, darker, behind it
    assert v.scene(img) == "exchange"
    run, taps = _run(monkeypatch, tmp_path, img)
    run.spent = ["exchange"] if asked else []
    run.on_exchange(img)
    assert taps == clicks


@pytest.mark.parametrize("left, over", ((0, 2), (1, 1), (3, 0), (None, 0)))
def test_rolls_spent_on_an_offer_count_for_the_limit(monkeypatch, tmp_path, left, over):
    run, _taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(v, "offers", lambda _img: [(415, 90, 2, False), (787, 20, 0, False)])
    monkeypatch.setattr(run, "_press", lambda *_: True)
    run.rolls = left
    run.on_temptation(None)
    assert run.board.over == over


def test_a_full_team_is_believed_at_once(monkeypatch, tmp_path):
    """Three free places were thought of, for one who joins: there is none."""
    run, _taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(v, "craftpower_change", lambda _img: 24)
    run.schema = 3
    run.pack = {"gains": {709: 15}, "slivers": set(), "over": 0, "base": 0,
                "allow": 5, "room": 3}
    run._settle([709])
    limit = _Limit(monkeypatch, run, {(0,): 4, (1,): 1, (2,): -12})
    run.on_teamlimit(None)
    assert limit.cancelled and run.pack["room"] == 0 and run.pack["allow"] == 0


@pytest.mark.parametrize("hint, step", ((None, (0, -2)), ((-0.9, 0.3), (-1, 0)),
                                        ((0.9, 0.3), (1, 0)), ((0.2, -0.9), (0, -2))))
def test_the_marker_of_the_final_boss_shows_the_way(hint, step):
    """Schema 4, the boss not seen: left, right, or two up, all leading on."""
    view = _map((960, 533), {(-1, 0): v.OPEN, (1, 0): v.OPEN, (0, -1): v.OPEN, (0, -2): v.OPEN})
    view.edges = {frozenset(((0, 0), n)) for n in ((-1, 0), (1, 0), (0, -1))} \
        | {frozenset(((0, -1), (0, -2)))}
    view.ends = {(-2, 0), (2, 0), (0, -3)}
    board = v.Board()
    board.update(view)
    board.hint = hint
    assert board.choose(view, 4, 4, 2) == step


def test_the_marker_is_found_anywhere_on_the_map():
    img = _canvas()
    assert v.final_boss_way(img) is None
    _paste(img, "finalboss", 330, 680)
    right, down = v.final_boss_way(img)
    assert right < -0.9 and 0.2 < down < 0.4


@pytest.mark.parametrize("ours, theirs, winning", (
    (0.9, 0.3, True), (0.9, 0.6, False), (0.5, 0.1, False), (1.0, 1.0, False), (0.9, 0.0, False)))
def test_a_fight_won_by_far(monkeypatch, ours, theirs, winning):
    monkeypatch.setattr(v, "health", lambda _img: (ours, theirs))
    assert v.winning(None) is winning


def test_no_ego_while_a_hard_fight_is_won_by_far(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    monkeypatch.setattr(v, "ego_ready", lambda *_: [(400, 950, 1)])
    bars = {"now": (0.9, 0.3)}
    monkeypatch.setattr(v, "health", lambda _img: bars["now"])
    run.kind = v.BOSS
    run.winning = [True]                # seen once already
    run._use_ego(None)
    bars["now"] = (0.04, 0.16)          # hidden for a moment
    run._use_ego(None)
    assert not taps
    bars["now"] = (0.8, 0.7)            # the lead is gone
    run._use_ego(None)
    assert len(taps) == 1


def test_one_hidden_look_does_not_hide_a_losing_fight(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, None)
    run.kind, looks = "fight", iter((True, False, True))
    monkeypatch.setattr(v, "losing", lambda _img: next(looks))
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    monkeypatch.setattr(v, "ego_ready", lambda *_: [(747, 950, 0)])
    run._use_ego(None)
    run._use_ego(None)
    assert not taps
    run._use_ego(None)
    assert taps == [(747, 950)]


@pytest.mark.parametrize("schema, rolls, step", (
    (5, 4, "side"), (5, 1, "side"), (5, 0, "boss"), (4, 4, "boss")))
def test_spare_rolls_are_used_up_in_the_last_schema(schema, rolls, step):
    """A fight each to the left and right, the boss two up, as in a real run."""
    view = _map((960, 533), {(0, -1): v.OPEN, (0, -2): v.BOSS, (-1, 0): v.OPEN, (1, 0): v.OPEN})
    view.edges = {frozenset(((0, 0), n)) for n in ((0, -1), (-1, 0), (1, 0))} \
        | {frozenset(((0, -1), (0, -2)))}
    board = v.Board()
    board.update(view)
    got = board.choose(view, schema, rolls, 3)
    assert got == (0, -2) if step == "boss" else got != (0, -2)


@pytest.mark.parametrize("rolls, rest, step", (
    (2, (0, -1), (0, -1)), (1, (0, -1), (0, -1)), (0, (0, -1), (0, -2)),
    (3, (1, 0), (0, -2)), (3, (0, 1), (0, -2))))
def test_a_respite_is_worth_one_roll_in_schema_4(rolls, rest, step):
    """On the way it takes one roll more; beside it, more than that."""
    nodes = {(0, -1): v.OPEN, (0, -2): v.BOSS, rest: v.OPEN}
    view = _map((960, 533), nodes)
    view.kinds = {rest: "respite"}
    view.edges = {frozenset(((0, 0), (0, -1))), frozenset(((0, -1), (0, -2))),
                  frozenset(((0, 0), rest))}
    board = v.Board()
    board.update(view)
    assert board.choose(view, 4, rolls, 3) == step


def test_the_detours_of_the_last_schema_stay_within_the_rolls():
    direct = [_play(seed, 4, rolls=7) for seed in range(150)]
    played = [_play(seed, 5, rolls=7) for seed in range(150)]
    assert sum(m > 7 for m, _left in played) <= sum(m > 7 for m, _left in direct) + 3
    assert sum(left for _m, left in played) < sum(left for _m, left in direct) - 100


def test_two_staggered_in_a_hard_fight_end_the_waiting(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(v, "losing", lambda _img: False)
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    monkeypatch.setattr(v, "ego_ready", lambda _img, *how: asked.append(how) or [(747, 950, 0)])
    monkeypatch.setattr(v, "health", lambda _img: (0.9, 0.9))
    for kind, down, uses in ((v.BOSS, 2, True), (v.BOSS, 1, False), ("fight", 3, False)):
        run, taps = _run(monkeypatch, tmp_path, None)
        monkeypatch.setattr(v, "staggered", lambda _img: down)
        run.kind, run.next_ego = kind, S.time.time() + 60
        run._use_ego(None)
        run._use_ego(None)
        assert bool(taps) is uses
    assert asked and all(how == (True, False) for how in asked)


def test_sanity_is_saved_while_all_is_well(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(v, "losing", lambda _img: False)
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "ego_ready", lambda _img, *how: asked.append(how) or [])
    for ours in (0.9, 0.6):
        run, _taps = _run(monkeypatch, tmp_path, None)
        monkeypatch.setattr(v, "health", lambda _img: (ours, 0.9))
        run.kind = v.BOSS
        run._use_ego(None)
    assert asked == [(False, True), (False, False)]


@pytest.mark.parametrize("y", (40, 148))
def test_the_pack_choice_is_known_with_its_title_at_either_height(y):
    img = _canvas()
    _paste(img, "packchoice", 76, y)
    assert v.scene(img) == "packchoice"


@pytest.mark.parametrize("moved", (0, v.MOVED_UP))
def test_the_gain_is_read_where_it_is_before_and_after_the_update(monkeypatch, moved):
    x, y, w, h = v.CRAFTPOWER_GAIN
    monkeypatch.setattr(v, "read_number", lambda _f, at, colour, *_: 24 if (
        at, colour) == ((x, y - moved, w, h), "red") else None)
    assert v.craftpower_change(None) == -24


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("limit, blocks, most", ((1, False, 7), (1, True, 11), (2, False, 8)))
def test_the_cards_are_rated_by_what_each_click_changes(monkeypatch, tmp_path, limit, blocks, most, seed):
    """A pack where a click on a card too many switches to it, or does nothing."""
    cards = [(400, "id"), (650, "id"), (900, "id"), (1200, "ego"), (1450, "ego")]
    worth = {400: 9, 650: 25, 900: -4, 1200: 12, 1450: 3}
    chosen, clicks = [], []

    def tap(at, *_a, **_k):
        x = at[0]
        clicks.append(x)
        if x in chosen:
            chosen.remove(x)
            return
        same = [c for c in chosen if (c < 1100) == (x < 1100)]
        if len(same) >= limit:
            if blocks:
                return
            chosen.remove(same[0])
        chosen.append(x)

    run, _taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(S, "_tap", tap)
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(S, "_until", lambda done, _s: done(None))
    monkeypatch.setattr(v, "card_chosen", lambda _f, x: x in chosen)
    monkeypatch.setattr(v, "card_replaces", lambda *_: False)
    monkeypatch.setattr(v, "team_room", lambda *_: 0)
    monkeypatch.setattr(v, "craftpower_change", lambda _f: sum(worth[c] for c in chosen))
    S.random.seed(seed)
    run._rate(None, cards)
    assert run.pack["gains"] == worth
    assert set(chosen) <= {650, 1200} and run.switches is not blocks
    assert len(clicks) <= most
    if not blocks:
        assert limit == 2 or set(chosen) == {650, 1200}


@pytest.mark.parametrize("title, shift", ((180, 0), (72, v.MOVED_UP)))
def test_the_sliver_buttons_are_found_in_both_layouts(monkeypatch, tmp_path, title, shift):
    img = _canvas()
    _paste(img, "respite", 80, title)
    assert v.scene(img) == "respite"
    x, y = S.SLIVERS[0][1]
    img[y + shift - 16:y + shift + 16, x - 90:x + 90] = (120, 30, 20)
    run, taps = _run(monkeypatch, tmp_path, img)
    assert run._spend_slivers(img) is True and taps == [(x, y + shift)]


@pytest.mark.parametrize("size", (1, 0.8))
def test_the_elite_rewards_are_found_in_both_sizes(size):
    img = _canvas()
    for name, x in (("recruit", 690), ("upgrade", 1105), ("decline", 1484)):
        tpl = cv2.resize(v.template(name), None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        img[292:292 + tpl.shape[0], x:x + tpl.shape[1]] = tpl
        at = v.elite_option(img, name)
        assert at and abs(at[0] - x - tpl.shape[1] / 2) < 4


def test_offers_that_cannot_be_read_leave_a_picture(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, _canvas())
    kept = []
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(S, "_keep_picture", lambda: kept.append(1) or "p.png")
    monkeypatch.setattr(run, "_press", lambda *_: True)
    run.on_temptation(None)
    assert kept == [1] and taps == [(1530, 650)]


@pytest.mark.parametrize("start, down, seen_at, end, most", (
    (0, True, 99, 12, 20), (12, True, 99, 12, 8), (12, False, 99, 0, 20),
    (0, True, 6, None, 9), (8, True, 6, 8, 0)))
def test_scrolling_ends_at_the_choice_or_the_end(monkeypatch, start, down, seen_at, end, most):
    """A list 12 notches long, which springs back when pushed past its end."""
    page = np.random.default_rng(1).integers(0, 255, (2400, 1920, 3), np.uint8)
    at, moves, turns = [start], [], []

    def scroll(n):
        turns.append(n)
        at[0] -= n

    def picture():
        y = 40 * at[0] + 200
        at[0] = min(12, max(0, at[0]))      # sprung back by the next look
        return page[y:y + 1080]
    monkeypatch.setattr(S, "gui", type("G", (), {"scroll": staticmethod(scroll)}))
    monkeypatch.setattr(S, "win_moveTo", lambda *a: moves.append(a))
    monkeypatch.setattr(S, "_wait", lambda s: None)
    monkeypatch.setattr(S, "frame", picture)
    S._scroll_until(down, lambda: at[0] >= seen_at)
    assert at[0] == end or end is None and 6 <= at[0] <= 9
    assert len(moves) == 1 and len(turns) <= most and set(turns) <= {-1 if down else 1}


def test_the_marker_is_found_as_it_is_since_the_update():
    img = _canvas()
    img[:] = 90
    icon = cv2.resize(v.template("finalboss"), None, fx=1.65, fy=1.65)
    y, x = 664, 389
    area = img[y:y + icon.shape[0], x:x + icon.shape[1]]
    area[:] = (0.55 * icon + 0.45 * area).astype(np.uint8)
    right, down = v.final_boss_way(img)
    assert right < -0.9 and 0.2 < down < 0.4


@pytest.mark.parametrize("rest, hint, die, step", (
    (True, None, 3, (-1, 0)), (True, (-0.9, 0.3), 1, (-1, 0)), (True, (-0.9, 0.3), 3, (-1, 0)),
    (False, (-0.9, 0.3), 3, (-1, 0)), (False, (0.9, 0.1), 1, (1, 0)), (False, None, 1, (1, 0))))
def test_an_unseen_boss_is_looked_for_past_the_respite(rest, hint, die, step):
    """An elite to the right; to the left, back over a cleared node, a respite
    too low to be in sight."""
    view = _map((960, 533), {(-1, 0): v.CLEARED, (1, 0): v.OPEN})
    view.edges = {frozenset(((0, 0), n)) for n in ((-1, 0), (1, 0))}
    board = v.Board()
    board.update(view)
    board.nodes.update({(-1, 1): v.CLEARED, (-1, 2): v.WAITING})
    board.edges |= {frozenset(((-1, 0), (-1, 1))), frozenset(((-1, 1), (-1, 2)))}
    if rest:
        board.rests.add((-1, 2))
    board.hint = hint
    assert board.choose(view, 4, 2, die) == step


@pytest.mark.parametrize("kind, used", (("fight", 0), ("elite", 1), (None, 1)))
def test_the_kind_of_fight_is_known_after_a_restart(monkeypatch, tmp_path, kind, used):
    _run(monkeypatch, tmp_path, None)
    board = v.Board()
    board.heading = kind
    S.save_progress(4, board, (1, 0))
    run, taps = _run(monkeypatch, tmp_path, None)
    assert run.kind == kind
    monkeypatch.setattr(v, "losing", lambda _img: False)
    monkeypatch.setattr(v, "winning", lambda _img: False)
    monkeypatch.setattr(v, "staggered", lambda _img: 0)
    monkeypatch.setattr(v, "health", lambda _img: (0.9, 0.9))
    monkeypatch.setattr(v, "scene", lambda _img: "battle")
    monkeypatch.setattr(v, "ego_ready", lambda *_: [(400, 960, 1)])
    monkeypatch.setattr(S, "win_moveTo", lambda *_: None)
    run._use_ego(None)
    assert len(taps) == used


@pytest.mark.parametrize("lost, free", ((0, False), (1, False), (2, True)))
def test_the_last_try_goes_all_out(monkeypatch, tmp_path, lost, free):
    _run(monkeypatch, tmp_path, None)
    board = v.Board()
    board.heading, board.lost = v.BOSS, lost
    S.save_progress(4, board, (1, 0))
    run, _taps = _run(monkeypatch, tmp_path, None)
    asked = []
    for name, value in (("losing", False), ("winning", False), ("staggered", 0),
                        ("health", (0.9, 0.9)), ("scene", "battle")):
        monkeypatch.setattr(v, name, lambda *_, value=value: value)
    monkeypatch.setattr(v, "ego_ready", lambda _img, *how: asked.append(how) or [])
    run._use_ego(None)
    assert asked == [(free, not free)]


def test_lost_tries_are_counted_until_the_next_node(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(v, "find", lambda *_a, **_k: (1300, 990))
    run.on_report(None)
    run.on_report(None)             # the click did not get through
    assert run.board.lost == 1
    run.retries = 0                 # the fight did start
    run.on_report(None)
    assert run.board.lost == 2 and S.load_progress()[1].lost == 2


@pytest.mark.parametrize("pending, waited", (((1, 0), 600), (None, 45)))
def test_a_fight_that_hangs_is_waited_for(monkeypatch, tmp_path, pending, waited):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    run.pending, clock = pending, [0.0]
    monkeypatch.setattr(S.time, "time", lambda: clock[0])
    monkeypatch.setattr(S, "_wait", lambda _s: clock.__setitem__(0, clock[0] + 1))
    monkeypatch.setattr(S, "gui", type("G", (), {
        "getActiveWindowTitle": staticmethod(lambda: S.p.LIMBUS_NAME),
        "PauseException": S.gui.PauseException}))
    monkeypatch.setattr(S, "now", type("N", (), {"button": staticmethod(lambda *_a, **_k: False)}))
    monkeypatch.setattr(v, "scene", lambda _img: None)
    monkeypatch.setattr(run, "speed_up", lambda: False)
    monkeypatch.setattr(S, "_keep_picture", lambda: "p.png")
    with pytest.raises(S.UnknownScreen):
        S.play(run)
    assert waited < clock[0] < waited + 5


@pytest.mark.parametrize("ago, won", ((5, 3), (300, 4)))
def test_a_lost_last_try_is_not_a_win_after_a_flicker(monkeypatch, tmp_path, ago, won):
    run, _taps = _run(monkeypatch, tmp_path, None)
    monkeypatch.setattr(S.p, "RUN_BATTLES_WON", 4, raising=False)
    monkeypatch.setattr(S.p, "RUN_BATTLES_LOST", 0, raising=False)
    monkeypatch.setattr(S, "_keep_picture", lambda: None)
    monkeypatch.setattr(v, "read_number", lambda *_: None)
    monkeypatch.setattr(v, "find", lambda _f, name, *_a, **_k: (143, 122) if name == "failed" else None)
    run.counted_won, run.won_at = False, S.time.time() - ago
    run.on_final(None)
    assert S.p.RUN_BATTLES_WON == won


@pytest.mark.parametrize("fails, ends", ((1, False), (5, False), (6, True)))
def test_a_missed_mouse_command_does_not_end_the_run(monkeypatch, tmp_path, fails, ends):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    left, let_go = [fails], []

    def node(_run_, _img):
        if left[0]:
            left[0] -= 1
            raise S.BridgeError("move failed (code 2)")
        run.finished = True
    scenes = iter(["node", "menu"] * 20)
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(S, "gui", type("G", (), {
        "getActiveWindowTitle": staticmethod(lambda: S.p.LIMBUS_NAME),
        "mouseUp": staticmethod(lambda: let_go.append(1)),
        "PauseException": S.gui.PauseException}))
    monkeypatch.setattr(v, "scene", lambda _img: next(scenes))
    monkeypatch.setitem(S._SCREENS, "node", node)
    monkeypatch.setitem(S._SCREENS, "menu", lambda *_: None)
    if ends:
        with pytest.raises(S.BridgeError):
            S.play(run)
    else:
        assert S.play(run) is True and len(let_go) == fails


@pytest.mark.parametrize("scenes, pressed, clicks", (
    (["map"], False, 1),                            # already on its way out
    (["respiteup", "respiteup", "map"], False, 3),
    (["respiteup", "respiteup", "map"], True, 1)))  # waits until it is gone
def test_an_uptie_screen_on_its_way_out_is_left_alone(monkeypatch, tmp_path,
                                                      scenes, pressed, clicks):
    run, taps = _run(monkeypatch, tmp_path, None)
    left = list(scenes)
    monkeypatch.setattr(v, "uptie_cards", lambda _img: [(293 + 269 * i, 345, 1) for i in range(6)])
    monkeypatch.setattr(run, "_press", lambda *_: pressed)
    monkeypatch.setattr(S, "frame", lambda: None)
    monkeypatch.setattr(v, "scene", lambda _img: left.pop(0))

    def until(there, _limit):
        while left:
            if there(None):
                return True
    monkeypatch.setattr(S, "_until", until)
    run.on_respiteup(None)
    assert len(taps) == clicks and not left


@pytest.mark.parametrize("gains, chosen, clicked", (
    ({1488: 20, 1738: 30}, 1, []), ({1488: 40, 1738: 30}, 1, [836]),
    ({1488: 20, 1738: 30}, 0, [1084]), (None, 1, [])))
def test_two_ego_for_the_same_place(monkeypatch, tmp_path, gains, chosen, clicked):
    img = _canvas()
    note = v.template("sameslot")
    img[334:334 + note.shape[0], 677:677 + note.shape[1]] = note
    rates = v.template("packrates")             # the pack shows through
    img[845:845 + rates.shape[0], 110:110 + rates.shape[1]] = rates // 3
    left = (836, 1084)[chosen] - 107
    img[366:684, left:left + 3] = (255, 110, 90)
    assert v.scene(img) == "sameslot"
    run, taps = _run(monkeypatch, tmp_path, img)
    run.pack = gains and {"gains": gains, "egos": [1488, 1738]}
    pressed = []
    monkeypatch.setattr(run, "_press", lambda at: pressed.append(at) or True)
    run.on_sameslot(img)
    assert [x for x, _y in taps] == clicked and pressed == [S.EQUIP]


def _past_the_boss():
    """Schema 3 ended with a "?" left undone before its boss; schema 4 begins
    on that boss, (0, 0), with one node done and one to do."""
    board = v.Board()
    board.nodes = {(0, 0): v.CLEARED, (-1, 0): v.SECRET, (1, 0): v.BOSS}
    board.edges = {frozenset(((-1, 0), (0, 0))), frozenset(((0, 0), (1, 0)))}
    board = board.following((1, 0))
    view = _map((900, 500), {(-1, 0): v.CLEARED, (-2, 0): v.CLEARED, (-3, 0): v.SECRET,
                             (1, 0): v.WAITING})
    view.edges = {frozenset(((c, 0), (c + 1, 0))) for c in range(-3, 1)}
    board.nodes[1, 0] = v.CLEARED
    board.train = (1, 0)
    board.update(view)
    return board, view


def test_what_was_left_in_an_earlier_schema_stays_there():
    board, view = _past_the_boss()
    assert board.behind == {(-1, 0), (-2, 0)}
    assert board.uncleared() == [(2, 0)] == board.to_do()
    assert board.choose(view, 4, 0, 3) != (-3, 0)
    again = v.Board.from_dict(json.loads(json.dumps(board.to_dict())))
    assert again.behind == board.behind
    # Without knowing what is behind, it was the one to go to.
    board.behind = set()
    assert (-2, 0) in board.to_do()


def test_what_lights_up_is_not_behind():
    board, view = _past_the_boss()
    view.nodes[-2, 0] = v.OPEN
    board.nodes.pop((-1, 0))
    board.update(view)
    assert board.behind == {(-2, 0)}


def test_a_node_clicked_twice_in_vain_is_left_out(monkeypatch, tmp_path):
    run, taps = _run(monkeypatch, tmp_path, _canvas())
    run.schema, run.board = 2, v.Board()
    view = _map((900, 500), {(1, 0): v.OPEN, (0, 1): v.OPEN})
    view.edges = {frozenset(((0, 0), (1, 0))), frozenset(((0, 0), (0, 1)))}
    monkeypatch.setattr(run, "_settled_map", lambda *_: (_canvas(), view))
    monkeypatch.setattr(S, "_until", lambda *_: None)
    monkeypatch.setattr(S, "_park", lambda: None)
    for name, value in (("scene", "map"), ("rolled", True), ("die_value", 1),
                        ("rolls_left", 3), ("schema_number", None), ("enemy_level", None),
                        ("final_boss_way", None)):
        monkeypatch.setattr(v, name, lambda _img, value=value: value)
    for _ in range(3):
        run.on_map(None)
    assert taps[0] == taps[1] != taps[2] and len(run.board.refused) == 1


def test_a_map_that_keeps_changing_is_read_by_what_most_looks_show(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    line = frozenset(((0, 0), (0, 1)))
    looks = []
    for i in range(8):
        view = _map((900, 500), {(0, 1): v.OPEN, **({(1, 0): v.WAITING} if i % 4 == 1 else {})})
        view.edges = {line} if i % 2 == 0 else set()
        looks.append(view)
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(v, "scene", lambda _img: "map")
    monkeypatch.setattr(v, "read_map", lambda _img: looks.pop(0))
    _img, view = run._settled_map()
    assert view.nodes == {(0, 0): v.TRAIN, (0, 1): v.OPEN} and view.edges == {line}
    assert len(looks) == 3


def test_a_map_still_gliding_is_not_taken(monkeypatch, tmp_path):
    run, _taps = _run(monkeypatch, tmp_path, _canvas())
    looks = [_map((900 + 20 * i, 500), {}) for i in range(8)]
    monkeypatch.setattr(S, "_wait", lambda _s: None)
    monkeypatch.setattr(v, "scene", lambda _img: "map")
    monkeypatch.setattr(v, "read_map", lambda _img: looks.pop(0))
    assert run._settled_map() == (None, None)


@pytest.mark.parametrize("zoom, seen", ((1, True), (1.5, False)))
def test_the_final_boss_marker_is_told_by_its_rim_when_it_is_bright(zoom, seen):
    """A boss node has such a rim too, but a larger one."""
    path = os.path.join(os.path.dirname(__file__), "data", "schema", "marker_bright.png")
    icon = cv2.resize(cv2.imread(path), None, fx=zoom, fy=zoom)
    img = _canvas()
    h, w = icon.shape[:2]
    img[215 - h // 2:215 - h // 2 + h, 690 - w // 2:690 - w // 2 + w] = icon
    way = v.final_boss_way(img)
    assert (way is not None) is seen
    if seen:
        assert way == pytest.approx((-0.65, -0.76), abs=0.03)
