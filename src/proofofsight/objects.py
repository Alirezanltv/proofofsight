"""Fixed objects that can hide people, marked by hand on background images (objects.json).

Every object has an outline and a base: the image row where it stands on the ground. It hides a
person if its base is lower in the image than the person's feet. The same rule serves real and
synthetic people. Nothing here comes from a detector. A base can also be a line of [x, row] points,
for a bench that stands at an angle.
"""

import functools
import json

import cv2
import numpy as np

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
        base = mark["base"]
        if isinstance(base, list):
            base = np.interp(np.arange(cfg.WIDTH), *np.transpose(base)).round().astype(np.int32)
        bases = np.where(region, np.maximum(bases, base), bases)
    return bases


def hides(bases: np.ndarray, foot_y: float) -> np.ndarray:
    """Pixels where a fixed object stands in front of someone whose feet are at row foot_y."""
    return bases > foot_y


def hidden_share(clip: str, box) -> float:
    """Share of a full-body box covered by fixed objects in front of the person."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    part = base_map(clip)[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    return float(hides(part, box[3]).mean()) if part.size else 0.0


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


def on_vehicle(clip: str, x: float, y: float) -> bool:
    """Is this spot covered by a parked vehicle? The ground there is under it or right behind it."""
    return _within(clip, "solid", x, y)
