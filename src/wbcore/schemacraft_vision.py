# SPDX-License-Identifier: GPL-3.0-or-later
"""Schemacraft: reading the screen and choosing the route.

Everything here works on one BGR frame of 1920x1080 and touches neither the
mouse nor the game, so it can be checked against screenshots."""

import os
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

_TPL = {}


def template(name, scale=1.0):
    if scale != 1.0:
        key = (name, round(scale, 3))
        if key not in _TPL:
            _TPL[key] = cv2.resize(template(name), None, fx=key[1], fy=key[1],
                                   interpolation=cv2.INTER_AREA)
        return _TPL[key]
    if name not in _TPL:
        from .utils.paths import ASSETS_DIR
        img = cv2.imread(os.path.join(ASSETS_DIR, "schemacraft", f"sc_{name}.png"))
        if img is None:
            raise FileNotFoundError(f"Schemacraft template {name} is missing")
        _TPL[name] = img
    return _TPL[name]


def _crop(frame, region):
    x, y, w, h = region
    x, y = max(0, int(x)), max(0, int(y))
    return frame[y:y + int(h), x:x + int(w)], x, y


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _scores(frame, name, region, scale=1.0):
    area, x0, y0 = _crop(frame, region)
    tpl = template(name, scale)
    if area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
        return None, x0, y0, tpl
    res = cv2.matchTemplate(_gray(area), _gray(tpl), cv2.TM_CCOEFF_NORMED)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0), x0, y0, tpl


def find(frame, name, region=(0, 0, 1920, 1080), conf=0.75, scale=1.0):
    """Centre of the best match, or None."""
    res, x0, y0, tpl = _scores(frame, name, region, scale)
    if res is None:
        return None
    _, best, _, (x, y) = cv2.minMaxLoc(res)
    if best < conf:
        return None
    return x0 + x + tpl.shape[1] // 2, y0 + y + tpl.shape[0] // 2


def find_all(frame, name, region=(0, 0, 1920, 1080), conf=0.75, scale=1.0):
    """Centres of every match, left to right."""
    res, x0, y0, tpl = _scores(frame, name, region, scale)
    if res is None:
        return []
    h, w = tpl.shape[:2]
    res, found = res.copy(), []
    while True:
        _, best, _, (x, y) = cv2.minMaxLoc(res)
        if best < conf:
            return sorted(found)
        found.append((x0 + x + w // 2, y0 + y + h // 2))
        res[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = 0


# --- which screen is this ------------------------------------------
# (scene, template, region). The order matters where two could match. The game's
# update of 24 December 2026 moved the row with the titles up by 108: the
# regions of those reach over both places.
_SCENES = (
    ("unclaimed",   "unclaimed",   (690, 340, 540, 90)),
    ("swap",        "swap",        (980, 750, 220, 110)),
    ("sameslot",    "sameslot",    (620, 300, 680, 100)),     # two E.G.O for one place
    ("teamlimit",   "teamlimit",   (740, 50, 420, 100)),
    ("forfeit",     "forfeit",     (600, 460, 360, 90)),
    ("final",       "final",       (20, 20, 260, 80)),
    ("report",      "report",      (30, 20, 400, 100)),
    ("elite",       "elite",       (40, 32, 420, 198)),
    ("sinnerpacks", "sinnerpacks", (640, 60, 420, 90)),
    ("schemaclear", "schemaclear", (40, 60, 600, 90)),
    ("respiteup",   "respiteup",   (340, 0, 260, 205)),
    ("exchange",    "exchange",    (800, 290, 390, 70)),       # E.G.O slivers for others
    ("respite",     "respite",     (50, 52, 230, 208)),
    ("packchoice",  "packchoice",  (50, 15, 400, 200)),      # at either of two heights
    ("packopen",    "packrates",   (100, 830, 220, 70)),
    ("startteam",   "startteam",   (160, 20, 320, 90)),
    ("prebattle",   "tobattle",    (1590, 920, 250, 100)),
    ("node",        "enter",       (1560, 900, 260, 130)),
    ("unreachable", "unreachable", (1560, 900, 260, 130)),    # a node looked at from afar
    ("map",         "rolls",       (1640, 775, 140, 75)),
    ("menu",        "continue",    (1500, 860, 280, 110)),
    ("menu",        "fresh",       (1500, 740, 280, 90)),
    ("menu",        "entermode",   (1500, 860, 280, 110)),
    ("battle",      "pause",       (1730, 15, 80, 80)),
    ("battle",      "turn",        (890, 770, 130, 78)),       # with the UI hidden
    ("drive",       "drive",       (530, 400, 270, 160)),
    ("event",       "acquire",     (1120, 60, 240, 780)),
    ("event",       "evdecline",   (1210, 60, 210, 780)),
    ("title",       "title",       (820, 790, 280, 90)),
    ("useslivers",  "useslivers",  (260, 2, 260, 198)),       # who is uptied with them
    ("upslivers",   "upslivers",   (400, 27, 260, 193)),      # who gets the 3 slivers
    ("spend",       "spendall",    (205, 57, 80, 170)),       # what to spend slivers on
    ("temptation",  "temptation",  (60, 57, 280, 193)),       # offers for rolls
    ("tutorial",    "helpback",    (84, 24, 120, 92)),         # the first time of anything
)


def scene(frame):
    """Name of the Schemacraft screen in the frame, or None."""
    for name, tpl, region in _SCENES:
        if find(frame, tpl, region):
            return name
    return None


def is_blue_button(frame, x, y):
    """The big buttons are vivid blue when they can be pressed, grey when not."""
    area, _, _ = _crop(frame, (x - 110, y - 30, 220, 60))
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    return float(((b > 100) & (b > r + 60) & (b > g + 60)).mean()) > 0.3


# --- numbers -------------------------------------------------------
_GLYPH = (24, 36)       # width, height
_GLYPHS = "0123456789"


def _boxes(mask, min_h):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h >= min_h and area >= 12 and w <= h:
            out.append((x, y, w, h, (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255))
    return sorted(out, key=lambda b: b[0])


def _glyph(img):
    """Fit to the glyph height, keep the proportions, centre."""
    w, h = _GLYPH
    nw = max(1, min(w, round(img.shape[1] * h / img.shape[0])))
    fit = cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w), np.uint8)
    x = (w - nw) // 2
    out[:, x:x + nw] = fit
    return out


def _digit(img):
    """(digit, score) for one character image."""
    cand = _glyph(img).astype(np.float32).ravel()
    norm = float(np.linalg.norm(cand)) or 1.0
    best = ("", 0.0)
    for d in (*_GLYPHS, "0thin"):
        ref = _gray(template(f"d{d}")).astype(np.float32).ravel()
        score = float(cand @ ref) / (norm * (float(np.linalg.norm(ref)) or 1.0))
        if score > best[1]:
            best = (d[0], score)
    h, w = img.shape
    if best[0] in "08" and best[0] and h >= 12 and w > 0.35 * h:
        # They can look the same but for the bar across the middle.
        bar = (img[h * 3 // 10:h * 7 // 10, w // 2] > 0).any()
        best = ("8" if bar else "0", best[1])
    return best


def number_mask(area, colour):
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    if colour == "blue":
        return ((b > 150) & (b > r + 35)).astype(np.uint8) * 255
    if colour == "red":
        return ((r > 130) & (r > g + 50) & (r > b + 50)).astype(np.uint8) * 255
    if colour == "green":
        return ((g > 140) & (g > r + 25) & (g > b + 25)).astype(np.uint8) * 255
    return ((b > 175) & (g > 175) & (r > 175)).astype(np.uint8) * 255


def read_number(frame, region, colour="blue", min_h=16, conf=0.72):
    """The whole number written in `colour` in the region, or None."""
    area, _, _ = _crop(frame, region)
    text = ""
    for _x, _y, _w, _h, img in _boxes(number_mask(area, colour), min_h):
        d, score = _digit(img)
        if score < conf:
            return None
        text += d
    return int(text) if text else None


def enemy_level(frame):
    """What the rolls over the limit added to the enemies' level, "+3" on the
    left of the map, or None when nothing is shown there."""
    area, _, _ = _crop(frame, (300, 206, 100, 38))
    text = ""
    for *_box, img in _boxes(number_mask(area, "red"), 12)[1:]:     # after the plus
        d, score = _digit(img)
        if score < 0.6:
            return None
        text += d
    return int(text) if text else None


WEEKLY_MENU = (1640, 155, 100, 36)      # "229" of 229/1000
WEEKLY_FINAL = (1108, 95, 40, 32)       # "570" of 570/1000
CRAFTPOWER = (985, 148, 85, 36)
CRAFTPOWER_GAIN = (1038, 132, 40, 20)
MOVED_UP = 108          # both are this much higher since the update


def craftpower(frame):
    """Craftpower on the open pack: with the chosen cards, when any is chosen."""
    x, y, w, h = CRAFTPOWER
    above = read_number(frame, (x, y - MOVED_UP, w, h), "blue")
    return read_number(frame, CRAFTPOWER, "blue") if above is None else above


def rolls_left(frame):
    """Rolls left on the map with the bonus rolls; the number is red at 0."""
    bonus = read_number(frame, (1797, 846, 24, 30), "blue", min_h=16, conf=0.6) \
        if find(frame, "rolls", (1640, 775, 140, 75)) else None
    left = _rolls_shown(frame)
    return None if left is None else left + min(bonus or 0, 5)


def _rolls_shown(frame):
    region = (1762, 786, 36, 54)
    n = read_number(frame, region, "white", min_h=24)
    if n is not None:
        return n
    area, _, _ = _crop(frame, region)
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    return 0 if ((r > 120) & (r > b + 60) & (r > g + 60)).mean() > 0.05 else None


def rolled(frame):
    """False while the die still shows its question mark."""
    return find(frame, "unrolled", (1560, 765, 85, 90), conf=0.75) is None


def die_value(frame):
    """Steps this roll allows, or None."""
    return read_number(frame, (1580, 775, 46, 72), "blue", min_h=36)


def schema_number(frame):
    """1 or 2 from the map's title, None for the others (not seen yet)."""
    got = [(float(_scores(frame, f"schema{n}", (290, 48, 60, 66))[0].max()), n)
           for n in (1, 2)]
    best = max(got)
    return best[1] if best[0] > 0.75 and best[0] - min(got)[0] > 0.15 else None


# --- the map -------------------------------------------------------
STEP = 247                                  # distance between nodes at full zoom
MAP_AREA = (130, 60, 1390, 815)            # clear of the panels around it
_WAITING = np.array((84, 76, 76))

OPEN, WAITING, CLEARED, TRAIN, BOSS = "open", "waiting", "cleared", "train", "boss"
SECRET = "secret"       # a red rim like a boss, with a question mark


@dataclass
class View:
    """What one frame of the map shows, on the node grid. The train is (0, 0)."""
    nodes: dict = field(default_factory=dict)       # (col, row) -> state
    at: dict = field(default_factory=dict)          # (col, row) -> screen x, y
    kinds: dict = field(default_factory=dict)       # (col, row) -> fight / event
    edges: set = field(default_factory=set)         # frozenset of two (col, row)
    step: float = STEP          # pixels between two nodes
    ends: set = field(default_factory=set)          # a line leads there, no node seen


def _density(mask, scale):
    """Share of the mask set in a node-sized box around every pixel."""
    side = round(86 * scale)
    return cv2.boxFilter((mask > 0).astype(np.float32), -1, (side, side),
                         borderType=cv2.BORDER_CONSTANT)


def _near(density, x, y, reach=26):
    """(share, x, y) of the densest box near a grid position."""
    h, w = density.shape
    x0, y0 = max(0, x - reach), max(0, y - reach)
    part = density[y0:min(h, y + reach + 1), x0:min(w, x + reach + 1)]
    if part.size == 0:
        return 0.0, x, y
    _, best, _, _ = cv2.minMaxLoc(part)
    ys, xs = np.where(part >= best - 0.01)
    return best, x0 + int(xs.mean()), y0 + int(ys.mean())


def _step(train, scale, layers, x0, y0):
    """Distance between nodes. The zoom gives it roughly; the neighbours that
    can be seen settle it."""
    rough = STEP * scale
    seen = []
    for density in layers:
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = round(train[0] + dc * rough - x0), round(train[1] + dr * rough - y0)
            if 30 < x < density.shape[1] - 30 and 30 < y < density.shape[0] - 30:
                share, px, py = _near(density, x, y)
                if share >= 0.42:
                    seen.append(abs(px + x0 - train[0]) if dc else abs(py + y0 - train[1]))
    return sum(seen) / len(seen) if seen else rough


def _blue(area):
    """Nodes in reach: flat blue, pulsing in brightness and faded while the
    map comes up."""
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    return ((b > 145) & (b - r > 58) & (b - g > 50)
            & (np.abs(g - r) < 45)).astype(np.uint8) * 255


def _orange(area):
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    return float(((r > 130) & (r - b > 60) & (r - g > 35) & (g > b)).mean())


def _flat(area, colour, tol):
    return (np.abs(area.astype(int) - colour).max(axis=2) <= tol).astype(np.uint8) * 255


def _edge(frame, a, b):
    """A drawn line crosses the gap between two neighbouring nodes: a narrow
    band along it is brighter, or bluer, than what lies on both sides."""
    mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
    upright = abs(a[0] - b[0]) < abs(a[1] - b[1])
    area, _, _ = _crop(frame, (mx - 32, my - 16, 64, 32) if upright
                       else (mx - 16, my - 32, 32, 64))
    rows = area.astype(np.float32).mean(axis=0 if upright else 1)
    if len(rows) < 64:
        return False
    for line, step in ((rows.mean(axis=1), 20), (rows[:, 0] - rows[:, 2], 25)):
        line = np.convolve(line, np.ones(5) / 5, mode="valid")      # 60 long
        for i in range(18, 42):
            if line[i] - max(line[i - 14], line[i + 14]) > step:
                return True
    return False


def _bosses(frame, scale):
    """Centres of the black nodes with a ragged red rim. The smaller one with
    an arrow, off the grid, only points to a boss out of sight."""
    x0, y0, w, h = MAP_AREA
    area, _, _ = _crop(frame, (x0, 0, w, y0 + h))
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    red = ((r > 120) & (b < 60) & (g < 60)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(red, np.ones((15, 15))))
    out, full = [], 200 * scale
    for x, y, bw, bh, _area in stats[1:]:
        if abs(bw - full) > 0.15 * full or bh > 1.15 * full:
            continue
        if bh > 0.85 * full:
            out.append((int(x + x0 + bw // 2), int(y + bh // 2)))
        elif y < 60 and bh > 0.4 * full:
            out.append((int(x + x0 + bw // 2), int(y + bh - full / 2)))
    return out


def _redness(img):
    """What is red in it; the greys the marker shines through drop out."""
    b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
    return np.clip(r - np.maximum(b, g), 0, 255).astype(np.float32)


def final_boss_way(frame):
    """(right, down) to the final boss, of length 1, by the marker that shows
    where it is from the middle of the map; None when there is none. It pulses,
    so one look can miss it. Since the update it is larger and half clear, and
    at its brightest its ragged red rim tells it better than the face in it."""
    area, x0, y0 = _crop(frame, (100, 100, 1720, 760))
    red, icon, best = _redness(area), _redness(template("finalboss")), (0.65, None)
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    rim = cv2.dilate(((r > 120) & (b < 60) & (g < 60)).astype(np.uint8), np.ones((9, 9)))
    rims = [(x + w / 2, y + h / 2) for x, y, w, h, _n in
            cv2.connectedComponentsWithStats(rim)[2][1:]
            if 115 <= w <= 140 and 115 <= h <= 140]
    for scale in (1.0, 1.65):
        tpl = cv2.resize(icon, None, fx=scale, fy=scale)
        res = np.nan_to_num(cv2.matchTemplate(red, tpl, cv2.TM_CCOEFF_NORMED),
                            nan=0.0, posinf=0.0, neginf=0.0)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score > best[0]:
            best = score, (x0 + x + tpl.shape[1] // 2, y0 + y + tpl.shape[0] // 2)
    for x, y in rims if best[1] is None else ():        # `res`: the larger one
        left, top = round(x - tpl.shape[1] / 2), round(y - tpl.shape[0] / 2)
        near = res[max(0, top - 12):top + 13, max(0, left - 12):left + 13]
        if near.size and near.max() > 0.4:
            best = float(near.max()), (round(x0 + x), round(y0 + y))
    if best[1] is None:
        return None
    way = np.array((best[1][0] - 960, best[1][1] - 533))
    return tuple(float(c) for c in way / max(1, np.linalg.norm(way)))


def _icon(frame, around, scale):
    score, kind = max((float(_scores(frame, tpl, around, scale)[0].max()), kind)
                      for tpl, kind in (("sword", "fight"), ("event", "event"),
                                        ("rest", "respite")))
    return kind if score > 0.4 else ""


def _cleared(frame, scale):
    return [(x + 12, y + 14) for x, y in
            find_all(frame, "cleared", MAP_AREA, conf=0.5, scale=scale)]


def train_beyond(frame, guess, step, known):
    """Where the train is while it is dragged out of sight: near the guess,
    so that the cleared nodes in sight are on known ones. `known` are those,
    relative to the train. None when they do not fit."""
    marks, best = _cleared(frame, step / STEP), None
    for x, y in marks:
        for c, r_ in known:
            at = (x - c * step, y - r_ * step)
            off = max(abs(at[0] - guess[0]), abs(at[1] - guess[1]))
            if off > 0.8 * step:
                continue
            fit = sum(any(abs(at[0] + kc * step - mx) < 25 and abs(at[1] + kr * step - my) < 25
                          for kc, kr in known) for mx, my in marks)
            if fit == len(marks) and (best is None or off < best[0]):
                best = off, (round(at[0]), round(at[1]))
    return best and best[1]


def read_map(frame):
    """The View of a map frame, or None while the train cannot be found."""
    # Larger schemas are drawn smaller; the train tells by how much.
    x, y, w, h = MAP_AREA
    half = cv2.resize(_gray(frame[y:y + h, x:x + w]), None, fx=0.5, fy=0.5,
                      interpolation=cv2.INTER_AREA)
    _, scale = max((float(cv2.matchTemplate(half, _gray(template("train", s / 200)),
                                            cv2.TM_CCOEFF_NORMED).max()), s / 100)
                   for s in range(60, 111, 2))
    # At half size that is 2% off at times, enough to lose nodes: once more.
    _, scale = max((float(_scores(frame, "train", MAP_AREA, s)[0].max()), s)
                   for s in (scale - 0.04, scale - 0.02, scale, scale + 0.02, scale + 0.04))
    train = find(frame, "train", MAP_AREA, conf=0.62, scale=scale)
    if train is None:
        return None
    area, x0, y0 = _crop(frame, MAP_AREA)
    b, g, r = (area[:, :, i].astype(int) for i in range(3))
    red = (((r > 120) & (b < 60) & (g < 60))).astype(np.uint8) * 255
    layers = ((OPEN, _density(_blue(area), scale), 0.42),
              (WAITING, _density(_flat(area, _WAITING, 7), scale), 0.42),
              (BOSS, _density(red, scale), 0.35))
    cleared = _cleared(frame, scale)
    bosses = _bosses(frame, scale)

    step = _step(train, scale, [d for _s, d, _n in layers[:2]], x0, y0)
    view = View({(0, 0): TRAIN}, {(0, 0): train})
    view.step = step
    cols = range(-int((train[0] - x0) // step) - 1, int((x0 + MAP_AREA[2] - train[0]) // step) + 2)
    rows = range(-int((train[1] - y0) // step) - 1, int((y0 + MAP_AREA[3] - train[1]) // step) + 2)
    for node in ((c, r_) for c in cols for r_ in rows):
        if node == (0, 0):
            continue
        x, y = round(train[0] + node[0] * step), round(train[1] + node[1] * step)
        boss = next((b for b in bosses if abs(b[0] - x) < 35 and abs(b[1] - y) < 35), None)
        if boss:
            # Also one half behind the upper edge, to know the way.
            view.nodes[node], view.at[node] = BOSS, (boss[0], max(boss[1], 70))
            if find(frame, "redask", (boss[0] - 60, boss[1] - 70, 120, 140), 0.6, scale):
                view.nodes[node] = view.kinds[node] = SECRET
            continue
        # The whole node has to be in the area, or its click may miss it.
        if not (40 <= x - x0 <= MAP_AREA[2] - 40 and 40 <= y - y0 <= MAP_AREA[3] - 40):
            continue
        done = [c for c in cleared if abs(c[0] - x) < 45 and abs(c[1] - y) < 45]
        if done:
            view.nodes[node], view.at[node] = CLEARED, done[0]
            continue
        for state, density, share in layers:
            got, px, py = _near(density, x - x0, y - y0)
            if got < share:
                continue
            around = (px + x0 - 60, py + y0 - 60, 120, 120)
            if state == WAITING and x < 250 and not _icon(frame, around, scale):
                continue            # the ragged edge has the grey of a node
            if state != BOSS and find(frame, "boss", around, 0.55, scale):
                state = BOSS
            view.nodes[node], view.at[node] = state, (px + x0, py + y0)
            if state in (OPEN, WAITING):
                icon = _crop(frame, (px + x0 - 32, py + y0 - 32, 64, 64))[0]
                view.kinds[node] = ("elite" if _orange(icon) > 0.15
                                    else _icon(frame, around, scale))
            break
    for (c, r_) in list(view.nodes):
        for other in ((c + 1, r_), (c, r_ + 1)):
            if other in view.nodes and _edge(frame, view.at[c, r_], view.at[other]):
                view.edges.add(frozenset(((c, r_), other)))
    # Lines to nodes out of sight, looked for halfway, clear of both nodes. A
    # few are only scenery; one look there tells.
    for (c, r_), (x, y) in view.at.items():
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            far = (round(x + dc * step * 0.92), round(y + dr * step * 0.92))
            if (c + dc, r_ + dr) not in view.nodes and _edge(frame, (x, y), far):
                view.ends.add((c + dc, r_ + dr))
    return view


# --- the route -----------------------------------------------------
def agreed(views):
    """One view out of several of the same map that differ in what pulses or
    is covered at times: what at least half of them show."""
    def often(sets):
        count = Counter(x for s in sets for x in s)
        return {x for x, n in count.items() if 2 * n >= len(views)}
    last = views[-1]
    out = View({}, {})
    out.step = last.step
    for node in often([w.nodes for w in views]):
        seen = [w for w in views if node in w.nodes]
        out.nodes[node] = Counter(w.nodes[node] for w in seen).most_common(1)[0][0]
        out.at[node] = seen[-1].at[node]
        kinds = Counter(w.kinds[node] for w in seen if w.kinds.get(node))
        if kinds:
            out.kinds[node] = kinds.most_common(1)[0][0]
    out.edges = often([w.edges for w in views])
    out.ends = often([w.ends for w in views]) - set(out.nodes)
    return out


FREE_SCHEMAS = 3        # up to here nodes are cleared past the roll limit too
# Clearing is worth it: the levels and packs stay, what a roll over the limit
# adds to the enemies (as many levels as the schema's number) ends with its
# boss. So only up to where that one gets dangerous, about:
OVER = {1: 6, 2: 8, 3: 9}
LAST_SCHEMA = 5         # rolls left over there are of no more use
TOUR = 10               # nodes planned for at once


def _rolls_for(steps):
    """Rolls it takes on average to go that far: each goes 1 to 3 steps."""
    need = [0.0]
    while len(need) <= steps:
        need.append(1 + sum(need[max(0, len(need) - k)] for k in (1, 2, 3)) / 3)
    return need[steps]


class Board:
    """One schema's map as far as it has been seen, in grid positions that
    stay put while the train moves."""

    def __init__(self):
        self.train = (0, 0)
        self.nodes = {}
        self.edges = set()
        self.visits = {(0, 0): 1}
        self.done = 0           # nodes cleared by going there
        self.ends = set()       # where a line leads to a node not seen yet
        self.nothing = set()    # looked at, and there was none
        self.partial = False    # begun in the middle: there may be more
        self.elites = set()     # where an elite was seen
        self.rests = set()      # and a respite: upgrades without a fight
        self.heading = None     # the kind of node last gone to
        self.lost = 0           # tries of the fight there
        self.hint = None        # which way the final boss is, see final_boss_way
        self.over = 0           # levels the enemies gained by rolls over the limit
        self.beaten = set()     # bosses of the schemas before, which keep their looks
        self.behind = set()     # nodes of the schemas before: no way back there
        self.refused = set()    # clicked in vain, so out of reach for whatever reason

    def following(self, step=None):
        """The empty board of the next schema, which begins on the boss just
        beaten: at `step` from the train, or under it. It knows the bosses
        beaten so far, as they stay on the map and look like the one to beat."""
        c, r = step or (0, 0)
        c, r = self.train[0] + c, self.train[1] + r
        board = Board()
        board.beaten = {(bc - c, br - r) for bc, br in self.beaten | {(c, r)}}
        board.nodes = {n: CLEARED for n in board.beaten}
        board.behind = {(nc - c, nr - r) for nc, nr in self.behind | set(self.nodes)}
        board.behind.discard((0, 0))
        return board

    def update(self, view):
        tc, tr = self.train
        put = lambda n: (n[0] + tc, n[1] + tr)
        # What lights up can be gone to, so it is none of the old ones.
        self.behind -= {put(n) for n, state in view.nodes.items() if state in (OPEN, TRAIN)}
        beaten = []
        for node, state in view.nodes.items():
            if state == TRAIN:
                self.nodes[put(node)] = CLEARED
            elif self.nodes.get(put(node)) != CLEARED or state == CLEARED:
                self.nodes[put(node)] = state
            elif state == BOSS:
                beaten.append(node)
        for node in beaten:             # an earlier schema's keeps its looks
            view.nodes[node] = CLEARED
        for edge in view.edges:
            self.edges.add(frozenset(put(n) for n in edge))
        old = {n for n in view.nodes if put(n) in self.behind}
        self.ends.update(put((c, r)) for c, r in view.ends if any(
            n in view.nodes and n not in old
            for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1))))
        self.elites.update(put(n) for n, kind in view.kinds.items() if kind == "elite")
        self.rests.update(put(n) for n, kind in view.kinds.items() if kind == "respite")

    def unseen(self):
        """Places a line leads to where no node was seen yet."""
        return sorted(e for e in self.ends if e not in self.nodes and e not in self.nothing)

    def fits(self, view, step=(0, 0)):
        """The view can be of this map, with the train gone on by `step`."""
        tc, tr = self.train[0] + step[0], self.train[1] + step[1]
        known = 0
        for (c, r), state in view.nodes.items():
            was = self.nodes.get((c + tc, r + tr))
            if was is None:
                continue
            known += 1
            if (c, r) != (0, 0) and (was == CLEARED) != (state == CLEARED) \
                    and BOSS not in (was, state):
                return False
        return known > 1 and (tc, tr) in self.nodes

    def to_dict(self):
        return {"train": self.train, "nodes": [[*n, s] for n, s in self.nodes.items()],
                "edges": [sorted(e) for e in self.edges], "ends": sorted(self.ends),
                "nothing": sorted(self.nothing), "elites": sorted(self.elites),
                "rests": sorted(self.rests), "heading": self.heading,
                "lost": self.lost,
                "visits": [[*n, k] for n, k in self.visits.items()],
                "done": self.done, "partial": self.partial, "over": self.over,
                "beaten": sorted(self.beaten),
                "behind": sorted(self.behind)}

    @classmethod
    def from_dict(cls, data):
        board = cls()
        board.train = tuple(data["train"])
        board.nodes = {(c, r): s for c, r, s in data["nodes"]}
        board.edges = {frozenset(tuple(n) for n in e) for e in data["edges"]}
        board.ends = {tuple(e) for e in data["ends"]}
        board.nothing = {tuple(e) for e in data["nothing"]}
        board.elites = {tuple(e) for e in data.get("elites", ())}
        board.rests = {tuple(e) for e in data.get("rests", ())}
        board.heading = data.get("heading")
        board.lost = data.get("lost", 0)
        board.visits = {(c, r): k for c, r, k in data["visits"]}
        board.done, board.partial = data["done"], data["partial"]
        board.over = data.get("over", 0)
        board.beaten = {tuple(e) for e in data.get("beaten", ())}
        board.behind = {tuple(e) for e in data.get("behind", ())}
        return board

    def moved(self, step):
        """The train went to `step`, given relative to where it was."""
        start = self.train
        self.train = (start[0] + step[0], start[1] + step[1])
        self.done += self.nodes.get(self.train) in (OPEN, WAITING)
        # The nodes on the way count as visited too.
        back, node = self.distances(start), self.train
        while node != start:
            self.visits[node] = self.visits.get(node, 0) + 1
            node = next((n for n in self.neighbours(node)
                         if back.get(n, 99) < back.get(node, 99)), start)
        self.nodes[self.train] = CLEARED

    def neighbours(self, node):
        c, r = node
        boss = self.boss()
        if boss is not None and any(boss in e for e in self.edges):
            boss = None
        # The line to a boss half in sight can be hidden. Until it is seen,
        # any node beside the boss may lead to it.
        return [n for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1))
                if n in self.nodes and n not in self.behind and n not in self.refused
                and (frozenset((node, n)) in self.edges
                                        or boss is not None and boss in (node, n))]

    def distances(self, start):
        dist, queue = {start: 0}, deque([start])
        while queue:
            node = queue.popleft()
            for n in self.neighbours(node):
                if n not in dist:
                    dist[n] = dist[node] + 1
                    queue.append(n)
        return dist

    def uncleared(self):
        return [n for n, s in self.nodes.items() if s in (OPEN, WAITING, SECRET)
                and n not in self.behind and n not in self.refused]

    def to_do(self):
        """The uncleared nodes a way is known to."""
        dist = self.distances(self.train)
        return [n for n in self.uncleared() if n in dist]

    def boss(self):
        return next((n for n, s in self.nodes.items() if s == BOSS), None)

    def complete(self, view, die):
        """Add the nodes the roll gets to that are out of sight, or cut off by
        the edge, but known from before. Their place may be off the screen."""
        x, y = view.at[0, 0]
        for node, dist in self.distances(self.train).items():
            step = (node[0] - self.train[0], node[1] - self.train[1])
            if step in view.nodes or dist > die:
                continue
            state = self.nodes[node]
            view.nodes[step] = OPEN if state in (OPEN, WAITING) else state
            view.at[step] = (round(x + step[0] * view.step), round(y + step[1] * view.step))

    def _to_boss(self, view, reach, schema, rolls, die):
        """The step to the boss by way of what the rolls suffice for, also if
        each went one step only: elites, and a respite that takes about one
        roll more; in the last schema all there is. None when no step gets
        nearer."""
        boss, here = self.boss(), self.distances(self.train)
        from_boss = self.distances(boss)
        direct = _rolls_for(max(0, here[boss] - die))
        worth = {}
        for n in self.uncleared():
            if n not in here:
                continue
            if n in self.rests:
                more = _rolls_for(max(0, here[n] - die)) + _rolls_for(from_boss[n]) - direct
                if schema >= LAST_SCHEMA or more < 1.5:
                    worth[n] = 3
            elif n in self.elites:
                worth[n] = 2
            elif schema >= LAST_SCHEMA:
                worth[n] = 1
        return self._toward(view, reach, self._tour(worth, rolls, die, lambda s: s), die)

    def _to_clear(self, view, reach, schema, rolls, die):
        """The step to clear the most on the way to the boss, without giving
        the enemies many more levels than OVER."""
        here = self.distances(self.train)
        worth = {n: 2 if n in self.elites else 1 for n in self.uncleared() if n in here}
        budget = rolls + (OVER[schema] - self.over) / schema
        return self._toward(view, reach, self._tour(worth, budget, die, _rolls_for), die)

    def _tour(self, worth, budget, die, rolls_for):
        """Where to go first to get the most worth on the way to the boss
        within that many rolls."""
        boss, here = self.boss(), self.distances(self.train)
        todo = sorted(worth, key=lambda n: (here[n], n))[:TOUR]
        dist = {n: self.distances(n) for n in todo}
        # Cheapest way to have done a set of nodes, by its last one.
        ways = {(1 << i, i): (rolls_for(max(0, here[n] - die)), i)
                for i, n in enumerate(todo)}
        best = (0, 0.0, None)
        for done in range(1, 1 << len(todo)):
            for last, node in enumerate(todo):
                if (done, last) not in ways:
                    continue
                cost, first = ways[done, last]
                whole = cost + rolls_for(dist[node][boss])
                if whole > budget:
                    continue            # any longer way is dearer still
                got = sum(worth[n] for i, n in enumerate(todo) if done >> i & 1)
                if (got, -whole) > (best[0], -best[1]):
                    best = got, whole, todo[first]
                for i, n in enumerate(todo):
                    if not done >> i & 1:
                        key, more = (done | 1 << i, i), cost + rolls_for(dist[node][n])
                        if key not in ways or more < ways[key][0]:
                            ways[key] = more, first
        return best[2] or boss

    def _toward(self, view, reach, goal, die):
        """The step that gets nearest to that node; None when none does."""
        far, (tc, tr) = 99, self.train
        here, to = self.distances(self.train), self.distances(goal)
        at = (goal[0] - tc, goal[1] - tr)
        if here.get(goal, far) <= die and at in view.nodes:
            return at
        steps = {n: (n[0] + tc, n[1] + tr) for n, s in view.nodes.items() if s == CLEARED}
        steps = {n: g for n, g in steps.items() if here.get(g, far) <= die}
        steps.update(reach)
        # As far as the roll goes; of two as good, the one with a fight.
        best = min(steps, key=lambda n: (to.get(steps[n], far), n not in reach, n),
                   default=None)
        if best is not None and to.get(steps[best], far) < to.get(self.train, far):
            return best

    def _to_unseen_boss(self, view, reach, die):
        """The step to where the boss should be while it is not in sight: it
        stands next to a respite; else the way its marker shows, also back
        over cleared nodes. None when neither tells."""
        here, (tc, tr) = self.distances(self.train), self.train
        right, down = self.hint or (0, 0)
        ahead = {n: (n[0] - tc) * right + (n[1] - tr) * down
                 for n in self.uncleared() if n in here}
        rests = [n for n in ahead if n in self.rests and ahead[n] >= 0]
        if rests:
            goal = min(rests, key=lambda n: (here[n], n))
        else:
            goal = max(ahead, key=lambda n: (round(ahead[n], 2), -here[n], n), default=None)
            if goal is None or ahead[goal] < 0.3:
                return None
        return self._toward(view, reach, goal, die)

    def choose(self, view, schema, rolls, die=1):
        """Where to go on this roll: a node of the view, relative to the
        train, or None when nothing can be reached. `rolls` is what is left
        after this one, None when unknown; `die` is how far this one goes.

        Schemas 1 to 3: the boss waits until the nodes seen are cleared, also
        with no rolls left, but for those that cost too many. Later: to the
        boss, by way of what there are rolls to spare for."""
        tc, tr = self.train
        near = self.distances(self.train)
        reach = {n: (n[0] + tc, n[1] + tr) for n, s in view.nodes.items()
                 if s == OPEN and (n[0] + tc, n[1] + tr) not in self.refused
                 or s == SECRET and near.get((n[0] + tc, n[1] + tr), 99) <= die}
        boss_here = next((n for n, s in view.nodes.items() if s == BOSS
                          and (n[0] + tc, n[1] + tr) not in self.refused), None)
        boss = self.boss()
        from_boss = self.distances(boss) if boss else {}
        far = 99

        def leaves(node):
            """Nodes still to do beside this one: the fewer, the sooner it is
            done, so that no dead end has to be come back for."""
            return sum(self.nodes[n] in (OPEN, WAITING) for n in self.neighbours(node))

        if boss in near:
            if schema > FREE_SCHEMAS:
                step = self._to_boss(view, reach, schema, rolls or 0, die)
            else:
                step = self._to_clear(view, reach, schema, rolls or 0, die)
            if step is not None:
                return step
        if schema > FREE_SCHEMAS and boss is None:
            step = self._to_unseen_boss(view, reach, die)
            if step is not None:
                return step
        picks = reach
        if picks:
            here = self.distances(self.train)
            if schema > FREE_SCHEMAS and boss is None:
                # Rolls are short and the boss is not in sight: the way the
                # final one is, or just outward, by way of nodes that lead on.
                right, down = self.hint or (0, 0)
                unseen = set(self.unseen())
                return min(picks, key=lambda n: (
                    leaves(picks[n]) == 0 and not any(
                        (picks[n][0] + c, picks[n][1] + r) in unseen
                        for c, r in ((1, 0), (-1, 0), (0, 1), (0, -1))),
                    -round(n[0] * right + n[1] * down, 2), -here.get(picks[n], 0), n))
            return min(picks, key=lambda n: (leaves(picks[n]),
                                             -from_boss.get(picks[n], 0),
                                             here.get(picks[n], far), n))
        # Nothing new in reach. Over cleared nodes to the nearest one left to
        # do, else to the boss, else to wherever is farthest and may show more.
        dist = self.distances(self.train)
        steps = {n: (n[0] + tc, n[1] + tr) for n, s in view.nodes.items()
                 if s == CLEARED and dist.get((n[0] + tc, n[1] + tr), far) <= die}
        goals = [t for t in self.uncleared() if t in dist]
        if not goals and boss in dist:
            if dist[boss] <= die and boss_here is not None:
                return boss_here
            goals = [boss]
        if goals:
            to = [self.distances(g) for g in goals]
            best = min(steps, key=lambda n: min(d.get(steps[n], far) for d in to),
                       default=None)
            if best is not None and min(d.get(steps[best], far) for d in to) \
                    < min(d[self.train] for d in to):
                return best
        if boss_here is not None and abs(boss_here[0]) + abs(boss_here[1]) <= die:
            return boss_here
        # No known way to anything: where the train has been least, or it
        # would go to and fro between the same nodes.
        return min(steps, key=lambda n: (self.visits.get(steps[n], 0), steps[n] == self.train,
                                         -dist[steps[n]], n), default=None)


# --- cards ---------------------------------------------------------
def pack_cards(frame):
    """Cards of an open pack: [(x, "id" | "ego")], left to right."""
    out = []
    for x, _y in find_all(frame, "reshuffle", (60, 770, 1800, 45), conf=0.72):
        ego = find(frame, "spin", (x - 145, 695, 200, 60), conf=0.6)
        out.append((x - 15, "ego" if ego else "id"))
    return out


def card_chosen(frame, x):
    """A chosen card of a pack has a blue outline down both sides. One that was
    clicked too early can glow the same way: the line below the cards then
    still says that none is selected."""
    if find(frame, "noneyet", (195, 880, 240, 42), 0.8):
        return False
    for left in (x - 124, x + 106):
        area = _crop(frame, (left, 340, 18, 400))[0]
        b, g, r = (area[:, :, i].astype(int) for i in range(3))
        if ((b > 150) & (b > r + 60) & (b > g + 50)).any(axis=1).mean() < 0.6:
            return False
    return True


def card_replaces(frame, x):
    """The identity is of a sinner already on the team."""
    return find(frame, "replaces", (x - 115, 268, 125, 40), 0.7) is not None


def craftpower_change(frame):
    """What the chosen cards do to the Craftpower; 0 when nothing is shown."""
    x, y, w, h = CRAFTPOWER_GAIN
    for at in ((x, y - MOVED_UP, w, h), CRAFTPOWER_GAIN):
        change = read_number(frame, at, "green", 12, 0.7) \
            or -(read_number(frame, at, "red", 12, 0.6) or 0)
        if change:
            return change
    return 0


def pack_tiers(frame):
    """Packs on offer: [(x, tier)], left to right."""
    out = []
    for x in (340, 817, 1294):
        tier = read_number(frame, (x - 26, 246, 52, 54), "blue", min_h=26, conf=0.75)
        if tier is None:
            area, _, _ = _crop(frame, (x - 26, 246, 52, 54))
            b, g, r = (area[:, :, i].astype(int) for i in range(3))
            mask = ((b > 120) & (b > r + 60)).astype(np.uint8) * 255
            got = [_digit(im)[0] for *_b, im in _boxes(mask, 26)]
            tier = int("".join(got)) if got else 0
        out.append((x + 135, tier))
    return out


def uptie_cards(frame):
    """Identities that can be uptied: [(x, y, bars now)], best first."""
    out = []
    for row in (345, 620):
        for col in range(6):
            x = 293 + 269 * col
            area, _, _ = _crop(frame, (x - 14, row + 42, 26, 36))
            b, g, r = (area[:, :, i].astype(int) for i in range(3))
            gold = ((r > 180) & (g > 110) & (b < 110)).astype(np.uint8) * 255
            bars = len(_boxes(gold, 12))
            if bars:
                out.append((x, row, bars))
    return sorted(out, key=lambda c: -c[2])


def event_choices(frame):
    """(gains without a consequence, decline, all gains): where to click for
    the options of an event in sight. Decline is None when it is not in sight;
    the last gain does not count as free then, its price may be further down."""
    left = (1120, 60, 240, 780)       # the chosen one stands further left
    gains = sorted(y for _x, y in find_all(frame, "acquire", left, 0.85))
    costs = [y for _x, y in find_all(frame, "consequence", left, 0.85)]
    decline = find(frame, "evdecline", (1210, 60, 210, 780), 0.7)
    free = []
    for i, y in enumerate(gains):
        end = gains[i + 1] if i + 1 < len(gains) else decline and decline[1]
        if end and not any(y < c < end for c in costs):
            free.append((1430, y - 43))         # its title
    return (free, decline and (1430, decline[1] - 44),
            [(1430, y - 43) for y in gains])


def event_confirm(frame, title, titles):
    """Where to click to confirm the choice with that title; None while it is
    not the chosen one. The tick stands under the chosen title."""
    tick = find(frame, "evconfirm", (1650, 60, 200, 860), 0.8)
    above = [t for t in titles if tick and t[1] < tick[1]]
    if above and max(above, key=lambda t: t[1]) == title:
        return tick[0], tick[1] + 49


def choice_list(frame):
    """The part of an event's screen that scrolls."""
    return cv2.cvtColor(_crop(frame, (1200, 60, 560, 850))[0], cv2.COLOR_BGR2GRAY)


def same_picture(a, b):
    """Nothing scrolled between the two; a flicker does not count."""
    return float((cv2.absdiff(a, b) > 40).mean()) < 0.01


def boss_choices(frame):
    """The red question mark: heights of the final bosses offered, from the
    top, and of "No change to the boss", None when that is not in sight."""
    same = find(frame, "nochange", (1200, 60, 560, 850), 0.7)
    gains = sorted(y for _x, y in find_all(frame, "acquire", (1120, 60, 240, 850), 0.85))
    if same:
        gains = [y for y in gains if abs(y - same[1]) > 20]
    return gains, same and same[1]


def boss_confirm(frame, y):
    """The tick of the choice whose gain stands at that height, or None."""
    tick = find(frame, "evconfirm", (1650, 60, 200, 860), 0.8)
    if tick and y - 130 < tick[1] < y:
        return tick[0], tick[1] + 49


def team_losses(frame):
    """Team Limit Exceeded: the identities that can go, [(x, y)], weakest
    first. The game sorts them down the columns."""
    out = []
    for y in (299, 552):
        for x, _y in find_all(frame, "craftsmall", (300, y, 1320, 34), conf=0.7):
            out.append((x + 14, y + 140))
    return sorted(out, key=lambda c: (round(c[0] / 60), c[1]))


def loss_chosen(frame, card):
    """That card of team_losses is chosen: a white frame, later a blue glow,
    down both sides."""
    x, y = card
    for left in (x - 92, x + 76):
        area = _crop(frame, (left, y - 110, 16, 220))[0]
        if (area.min(axis=2) > 170).any(axis=1).mean() > 0.8:
            continue
        hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
        if (cv2.inRange(hsv, (108, 150, 90), (128, 255, 255)) > 0).mean() < 0.08:
            return False
    return True


def _fighters(hsv):
    """(left edges of the fighters' blocks along the bottom, their size). They
    are centred; each has the gold tier mark of its base E.G.O at the same
    place. Seven and eight are drawn smaller, to fit."""
    h, s, val = (hsv[:, :, i] for i in range(3))
    gold = (h >= 12) & (h <= 30) & (s > 110) & (val > 85)
    found = [], 1.0
    for n in range(1, 9):
        size, middle, step, share = {7: (0.857, 835, 268.7, 0.02),
                                     8: (0.76, 848, 235, 0.02)}.get(
            n, (1.0, 810, min(319, 1878 / n), 0.05))
        lefts = [int(middle + (i - (n - 1) / 2) * step) for i in range(n)]
        y0, y1 = _low(891, size), _low(909, size)
        if min(gold[y0:y1, x + round(94 * size):x + round(120 * size)].mean()
               for x in lefts) > share:
            found = lefts, size
    return found


def _low(y, size):
    """Where that height is when the blocks, which stand on the bottom edge,
    are drawn in another size."""
    return round(1080 - (1080 - y) * size)


def health(frame):
    """(ours, theirs) as shares of 1: the bars grow outward from the middle.
    Portraits can hide a piece of them."""
    y = 853 if _fighters(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))[1] == 1.0 else 888
    hsv = cv2.cvtColor(frame[y - 14:y + 15], cv2.COLOR_BGR2HSV)
    h, s, val = (hsv[:, :, i] for i in range(3))
    green = (h > 55) & (h < 95) & (s > 110) & (val > 40)
    red = ((h < 8) | (h > 172)) & (s > 130) & (val > 40)

    def share(bar, start, way):
        seen, last = bar.sum(axis=0) >= 5, start
        for x in range(start, start + way * 700, way):
            if seen[x]:
                last = x
            elif abs(x - last) > 130:
                break
        return abs(last - start) / 700
    return share(green, 882, -1), share(red, 1032, 1)


def losing(frame):
    """Under half our health, and the enemies no worse off by much."""
    ours, theirs = health(frame)
    return 0 < ours < 0.45 and theirs > 0.75 * ours


def winning(frame):
    """Far ahead: most of our health left, the enemies under half as well off."""
    ours, theirs = health(frame)
    return ours > 0.7 and 0 < theirs < 0.5 * ours


def staggered(frame):
    """How many of our fighters are staggered: it is written across them."""
    size = _fighters(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))[1]
    return len(find_all(frame, "stagger", (0, 930, 1920, 90), 0.65, size / 0.857))


def ego_ready(frame, at_any_cost=False, careful=False):
    """E.G.O that can be used now, [(x, y, slot)]: the card has a coloured
    frame (grey: sin resources missing, or staggered), and the fighter's sanity
    is not below 0 (a red disc; the blue one pales to grey towards 0), as it
    may corrode then: worth it only `at_any_cost`. When `careful`, not with one
    near 0 either: each E.G.O takes sanity, and with little of it clashes are
    lost."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lefts, size = _fighters(hsv)
    y0, y1 = _low(905, size), _low(1000, size)

    def framed(x):
        area = hsv[y0:y1, x - 6:x + 7]
        return ((area[:, :, 1] > 110) & (area[:, :, 2] > 70)).mean(axis=0).max() > 0.8

    out = []
    for left in lefts:
        disc = hsv[_low(1008, size):_low(1028, size),
                   left + round(250 * size):left + round(272 * size)]
        if not at_any_cost and (((disc[:, :, 0] < 9) | (disc[:, :, 0] > 170)) & (disc[:, :, 1] > 60)
                & (disc[:, :, 2] > 60)).mean() > 0.3:
            continue
        if careful and disc[:, :, 1].mean() < 90:
            continue
        for slot in range(4):
            x = left + round((72 + 53 * slot) * size)
            if framed(x) and framed(x + round(49 * size)):
                out.append((x + round(25 * size), _low(950, size), slot))
    return out


def elite_option(frame, name):
    """Middle of the heading of that elite reward: recruit, upgrade, decline.
    The cards are a fifth smaller since the update."""
    cards = (50, 280, 1840, 60)
    return find(frame, name, cards) or find(frame, name, cards, scale=0.8)


def respite_shift(frame):
    """How much lower the sliver buttons of the Respite are: since the update
    its title is higher and they are lower."""
    title = find(frame, "respite", (50, 52, 230, 208))
    return MOVED_UP if title and title[1] < 150 else 0


def is_lit(frame, x, y):
    """The small sliver buttons of the Respite: dark blue when they can be
    pressed, grey when not."""
    b, _g, r = _crop(frame, (x - 90, y - 16, 180, 32))[0].reshape(-1, 3).mean(axis=0)
    return float(b - r) > 20


TEAM_SIZES = {1: 5, 3: 9}         # how many identities a team can have, by schema
TEAM_SIZE = 7               # in schema 2; later there is room for more


def team_room(frame, schema):
    """Free places on the team, from the bar under a pack. It shows six; a blue
    arrow at its end says there are more, not how many: from schema 3 on there
    may be a place then, the game tells."""
    count = sum(float(_crop(frame, (113 + 261 * i, 945, 88, 90))[0].std()) > 25
                for i in range(6))
    b, _g, r = (_crop(frame, (1597, 975, 16, 26))[0][:, :, i].astype(int) for i in range(3))
    more = ((b > 120) & (b > r + 40)).mean() > 0.2
    if schema > 2 and more:
        return 1
    return max(0, TEAM_SIZES.get(schema, TEAM_SIZE) - count - more)


def limit_change(frame):
    """Team Limit Exceeded: what happens to the Craftpower in all, with the new
    identities in and the chosen ones out. None when it cannot be read."""
    mask = number_mask(_crop(frame, (1488, 118, 84, 42))[0], "white")
    text = ""
    for *_box, img in _boxes(mask, 25):
        d, score = _digit(img)
        if score < 0.7:
            return None
        text += d
    if not text:
        return None
    plus = any(18 <= h < 25 for _x, _y, _w, h, _img in _boxes(mask, 18))
    return int(text) if plus else -int(text)


def spend_cards(frame):
    """What the slivers can be spent on, [(x, y)]: TETH E.G.O first, they are
    the ones used in the fights."""
    cards = []
    for i in range(5):
        x = 588 + 230 * i
        if float(_crop(frame, (x - 95, 180, 190, 250))[0].std()) > 20:
            cards.append((find(frame, "teth", (x + 25, 175, 85, 42), 0.75) is None, x))
    return [(x, 310) for _other, x in sorted(cards)]


def sliver_cards(frame):
    """Upgrade: who can get the slivers, [(x, y)], best first: who has the most
    already is closest to the next uptie; then the identities of three."""
    cards = []
    for i in range(12):
        x, y = 256 + 281 * (i % 6), 405 + 302 * (i // 6)
        if float(_crop(frame, (x - 90, y - 90, 180, 180))[0].std()) < 25:
            continue
        area = _crop(frame, (x - 30, y + 38, 60, 78))[0]
        digits = _boxes(number_mask(area, "white"), 30)
        have = int("".join(_digit(b[-1])[0] for b in digits) or 0)
        drop = digits[0][1] - 9 if digits else 0        # some cards sit lower
        area = _crop(frame, (x - 58, y - 130 + drop, 22, 30))[0].astype(int)
        three = ((area[:, :, 2] > 180) & (area[:, :, 0] < 90)).mean() > 0.3
        cards.append((-have, not three, i, (x, y)))
    return [card for *_order, card in sorted(cards)]


_THIN = tuple("t0 t1 t2 t3 t4 t5 t6 t7 t8 t9".split())


def _thin_digit(img):
    """A digit of the thin font of the running text."""
    def soft(g):
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5).ravel()
        return g / (float(np.linalg.norm(g)) or 1.0)

    cand = soft(_glyph(img))
    return max((float(cand @ soft(_gray(template(name)))), name[1]) for name in _THIN)


def slot_choice(frame):
    """Two E.G.O for one place: [(x, chosen now)], left to right."""
    out = []
    for x in (836, 1084):
        area, _, _ = _crop(frame, (x - 110, 420, 8, 200))       # the blue frame around it
        b, g, r = (area[:, :, i].astype(int) for i in range(3))
        out.append((x, bool(((b > 120) & (b > r + 40) & (b > g + 40)).any(axis=1).mean() > 0.5)))
    return out


def offers(frame):
    """Temptation: [(x, Craftpower, rolls it costs, someone has to leave)]."""
    out = []
    for x in (415, 787, 1158):
        for y in (766, 783):        # lower since the update of 24 Dec 2026
            b, g, r = (_crop(frame, (x + 34, y, 62, 34))[0][:, :, i].astype(int)
                       for i in range(3))
            mask = ((np.maximum(b, r) > 130) & (abs(b - r) > 30)).astype(np.uint8) * 255
            read = [_thin_digit(img) for *_box, img in _boxes(mask, 13)]
            if read:
                break
        if not read or min(read)[0] < 0.7:
            continue
        gain = int("".join(d for _score, d in read))
        # A plus is as high as wide, a minus flat; neither known: not taken.
        first = min(_boxes(mask, 13), key=lambda box: box[0])[0]
        rows = np.flatnonzero(mask[:, :first].any(axis=1))
        if not len(rows) or rows[-1] - rows[0] < 6:
            gain = -gain
        b, g, r = (_crop(frame, (x - 10, 232, 68, 44))[0][:, :, i].astype(int) for i in range(3))
        cost = _boxes(((r > 90) & (r > g + 50)).astype(np.uint8) * 255, 25)
        rolls = int("".join(_digit(img)[0] for *_box, img in cost) or 0)
        full = find(frame, "teamsize", (x - 160, 595, 320, 130), 0.7) is not None
        out.append((x, gain, rolls, full))
    return out
