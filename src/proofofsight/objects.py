"""Fixed objects that can hide people, marked by hand on background images (objects.json).

Every object has an outline and a base: the image row where it stands on the ground. It hides a
person if its base is lower in the image than the person's feet. The same rule serves real and
synthetic people. Nothing here comes from a detector. A base can also be a line of [x, row] points,
for a bench that stands at an angle. For a parked vehicle ("solid") the line follows its wheels.
"""

import functools
import json

import cv2
import numpy as np
from scipy.signal import find_peaks

from . import config as cfg
from .footage import BACKGROUND
from .labels import camera_of

FILE = cfg.ROOT / "objects.json"


def _bars(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Railing bars inside a region: thin upright lines that differ from what is beside them."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    beside = cv2.medianBlur(grey, 31)
    thin = (cv2.absdiff(grey, beside) > 9).astype(np.uint8)
    upright = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((15, 2), np.uint8))
    return cv2.dilate(upright, np.ones((3, 3), np.uint8)).astype(bool) & region


def _railing(mark: dict, clip: str, region: np.ndarray) -> np.ndarray:
    """Bars found in this clip, or, where `bars` lists clips, bars found in at least two of them.

    The railing never moves, but light changes which bars stand out in a single clip.
    """
    clips = [clip] if mark["bars"] is True else mark["bars"]
    found = [_bars(cv2.imread(str(BACKGROUND / f"{c}.png")), region) for c in clips]
    return np.sum(found, axis=0) >= min(2, len(clips))


def _profile(outline) -> tuple[int, np.ndarray, np.ndarray]:
    """First column, and the highest and lowest row of an outline in each of its columns."""
    points = np.array(outline, np.int32)
    corner = points.min(0)
    width, height = points.max(0) - corner + 1
    filled = np.zeros((height, width), np.uint8)
    cv2.fillPoly(filled, [points - corner], 1)
    return int(corner[0]), corner[1] + filled.argmax(0), corner[1] + height - 1 - filled[::-1].argmax(0)


def ground_line(mark: dict) -> np.ndarray:
    """The row where a mark stands on the ground, for every column of the picture.

    A parked vehicle touches the ground at its wheels: the places where its lower edge dips. Seen at
    an angle, its far wheel is higher in the picture, so the line runs from wheel to wheel. It stays
    level beyond the last wheels, and nothing between them can lift it.
    """
    base, columns = mark["base"], np.arange(cfg.WIDTH)
    if isinstance(base, list):
        return np.interp(columns, *np.transpose(base)).round().astype(np.int32)
    if not mark.get("solid"):
        return np.full(cfg.WIDTH, base, np.int32)
    left, high, low = _profile(mark["outline"])
    found = find_peaks(low, prominence=max(2, 0.04 * (low.max() - high.min())), plateau_size=1)[1]
    deepest = np.flatnonzero(low == low.max())
    touch = sorted({*found["left_edges"], *found["right_edges"], deepest[0], deepest[-1]})
    line: list = []
    for x in touch:  # the lower hull: drop any point that lies above the line between its neighbours
        while len(line) > 1 and ((low[line[-1]] - low[line[-2]]) * (x - line[-2])
                                 <= (low[x] - low[line[-2]]) * (line[-1] - line[-2])):
            line.pop()
        line.append(x)
    drawn = np.interp(columns - left, line, low[line])
    return (drawn + base - low.max()).round().astype(np.int32)


@functools.lru_cache(maxsize=4)
def base_map(clip: str) -> np.ndarray:
    """For each pixel, the base row of the nearest fixed object covering it (0 where none)."""
    camera = camera_of(clip)
    height = cfg.frame_height(camera)
    marks = json.loads(FILE.read_text())[camera]
    bases = np.zeros((height, cfg.WIDTH), np.int32)
    for mark in marks:
        if clip not in mark.get("clips", [clip]) or mark.get("no_standing") or mark.get("occupied"):
            continue
        region = np.zeros(bases.shape, np.uint8)
        cv2.fillPoly(region, [np.array(mark["outline"], np.int32)], 1)
        region = region.astype(bool)
        if mark.get("bars"):
            region = _railing(mark, clip, region)
        bases = np.where(region, np.maximum(bases, ground_line(mark)), bases)
    return bases


def hides(bases: np.ndarray, foot_y: float) -> np.ndarray:
    """Pixels where a fixed object stands in front of someone whose feet are at row foot_y."""
    return bases > foot_y


def hidden_share(clip: str, box, foot_y: float | None = None) -> float:
    """Share of a full-body box covered by fixed objects in front of the person.

    `foot_y` is the foot row that decided what was drawn in front of a pasted person. Their box ends
    at the soles, which is a little higher than where a label would end.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    part = base_map(clip)[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    return float(hides(part, box[3] if foot_y is None else foot_y).mean()) if part.size else 0.0


@functools.lru_cache(maxsize=None)
def _staying(clip: str) -> np.ndarray:
    """Pixels of real people who stay put for most of a clip, so that its background shows them."""
    camera = camera_of(clip)
    there = np.zeros((cfg.frame_height(camera), cfg.WIDTH), np.uint8)
    for mark in json.loads(FILE.read_text())[camera]:
        if mark.get("occupied") and clip in mark.get("clips", [clip]):
            cv2.fillPoly(there, [np.array(mark["outline"], np.int32)], 1)
    return there


def occupied(clip: str, box) -> bool:
    """Would someone with this box cover a real person who never leaves?"""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    part = _staying(clip)[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    return bool(part.size and part.mean() > 0.05)


@functools.lru_cache(maxsize=None)
def _outlines(clip: str, kind: str) -> tuple:
    marks = json.loads(FILE.read_text())[camera_of(clip)]
    return tuple(np.array(m["outline"], np.float32) for m in marks
                 if m.get(kind) and clip in m.get("clips", [clip]))


def _within(clip: str, kind: str, x: float, y: float) -> bool:
    return any(cv2.pointPolygonTest(o, (float(x), float(y)), False) >= 0 for o in _outlines(clip, kind))


def can_stand(clip: str, x: float, y: float) -> bool:
    """False on closed doors and walls. Real labels fall there when a door was open."""
    return not _within(clip, "no_standing", x, y)


@functools.lru_cache(maxsize=None)
def _vehicles(clip: str) -> np.ndarray:
    """Every pixel from the top of a parked vehicle down to the line where it stands."""
    camera = camera_of(clip)
    there = np.zeros((cfg.frame_height(camera), cfg.WIDTH), bool)
    rows = np.arange(len(there))[:, None]
    for mark in json.loads(FILE.read_text())[camera]:
        if mark.get("solid") and clip in mark.get("clips", [clip]):
            left, high, low = _profile(mark["outline"])
            here = slice(max(0, left), min(cfg.WIDTH, left + len(high)))
            inside = slice(here.start - left, here.stop - left)
            ground = np.maximum(low[inside], ground_line(mark)[here])
            there[:, here] |= (rows >= high[inside]) & (rows <= ground)
    return there


def on_vehicle(clip: str, x: float, y: float) -> bool:
    """Is this spot covered by a parked vehicle, or under it, or right behind it?"""
    there, x, y = _vehicles(clip), round(x), round(y)
    return 0 <= y < there.shape[0] and 0 <= x < there.shape[1] and bool(there[y, x])
