# SPDX-License-Identifier: GPL-3.0-or-later
"""SAIKAI: Ryoshu's slots near the right end of the row are found, and she
dodges every turn while an ally is up. Played through fight() on a drawn screen."""
import cv2
import numpy as np
import pytest

from wbcore import battle as B
from wbcore.utils import params as p
from wbcore.utils import utils as U

GEAR = (266, 850)          # start gear of a 9-column chain
GEAR_END = (266 + 140 + 9 * 115, 850)


class _TurnOver(Exception):
    pass


def _screen(portrait_x, swirl_xs):
    img = np.full((1080, 1920, 3), 40, np.uint8)
    for name, xs in (("ryoshu", [portrait_x]), ("evade", swirl_xs)):
        art = cv2.imread(U.PTH[name])
        h, w = art.shape[:2]
        for x in xs:
            img[992 - h // 2:992 - h // 2 + h, x - w // 2:x - w // 2 + w] = art
    return img


@pytest.fixture
def turn(monkeypatch):
    """Play one turn; returns (slots clicked to evade, chain offsets)."""
    def play(portrait_x, swirl_xs, top=(), bottom=(), dead=0, s3_only=True):
        img = _screen(portrait_x, swirl_xs)
        clicks, chains = [], []

        def shot(region=(0, 0, 1920, 1080), **_k):
            x, y, w, h = [int(v) for v in region]
            return img[y:y + h, x:x + w].copy()

        def press(key, *_a, **_k):
            if key == "enter":
                raise _TurnOver

        monkeypatch.setattr(p, "WINDOW", (0, 0, 1920, 1080))
        monkeypatch.setattr(U, "_PIPELINE_CACHE", None)
        monkeypatch.setattr(U.gui, "screenshot", shot)
        monkeypatch.setattr(B, "screenshot", shot)
        monkeypatch.setattr(B.time, "sleep", lambda *_a: None)
        monkeypatch.setattr(B, "win_moveTo", lambda *_a, **_k: None)
        monkeypatch.setattr(B, "win_click", lambda x, y, **_k: clicks.append(x))
        monkeypatch.setattr(B.gui, "press", press)
        monkeypatch.setattr(B.now, "button", lambda name, *_a, **_k: name == "pause")
        monkeypatch.setattr(B.now_rgb, "button", lambda *_a, **_k: False)
        monkeypatch.setattr(B.loc, "button", lambda *_a, **_k: True)
        monkeypatch.setattr(B.LocateEdges, "try_locate",
                            lambda path, **_k: (GEAR if path == U.PTH["gear"] else GEAR_END) + (0, 0))
        monkeypatch.setattr(B, "chain", lambda *_a, force_offsets=None, **_k:
                            chains.append(dict(force_offsets)))
        monkeypatch.setattr(B, "_ryoshu_top_s3_columns", lambda *_a: set(top))
        monkeypatch.setattr(B, "_ryoshu_bottom_s3_columns",
                            lambda cols, skip: {c for c in bottom if c in cols and c not in skip})
        for name, value in dict(RUN_SCRIPT="saikai_ryoshu", SAIKAI_BATTLE=0, SAIKAI_S3_ONLY=s3_only,
                                SAIKAI_DEPLOYED=8, DEAD=dead, WINRATE=False).items():
            monkeypatch.setattr(p, name, value, raising=False)
        with pytest.raises(_TurnOver):
            B.fight()
        return clicks, chains[0]
    return play


TOP, BOTTOM = B._SAIKAI_S3_UPPER_OFF, B._SAIKAI_S3_BOTTOM_OFF


def test_a_slot_past_x_1350_is_found_and_dodges_instead_of_the_s3(turn):
    clicks, offsets = turn(1214, [1339], bottom=[7])
    assert set(offsets) == {7, 8}
    assert clicks and abs(clicks[0] - 1339) <= 2


def test_s3_on_top_in_every_slot_still_dodges_with_one(turn):
    clicks, offsets = turn(1214, [1339], top=[7, 8])
    assert offsets == {7: BOTTOM, 8: TOP}
    assert len(clicks) == 1 and abs(clicks[0] - 1214) <= 2


def test_a_single_slot_with_s3_on_top_dodges(turn):
    clicks, offsets = turn(700, [], top=[3])
    assert list(offsets.values()) == [BOTTOM] and len(clicks) == 1


def test_a_top_s3_is_kept_when_another_slot_can_dodge(turn):
    clicks, offsets = turn(545, [665], top=[1])
    assert offsets == {1: TOP, 2: BOTTOM}
    assert len(clicks) == 1 and abs(clicks[0] - 665) <= 2


def test_no_dodge_and_s3_kept_once_every_ally_is_down(turn):
    clicks, offsets = turn(1214, [1339], top=[7, 8], dead=7)
    assert offsets == {7: TOP, 8: TOP} and clicks == []
