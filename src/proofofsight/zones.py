"""Boxes, zones and hits. A box is (x1, y1, x2, y2) in pixels."""

from collections import Counter

import numpy as np

from . import config as cfg


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def is_hit(box, detections, threshold: float = cfg.IOU_HIT) -> bool:
    """The one hit rule, used for real people, synthetic people and both controls."""
    return any(iou(box, d) >= threshold for d in detections)


def foot(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, box[3]


def zone_of(x: float, y: float, frame_h: int) -> tuple[int, int]:
    """Grid cell (column, row) of a foot point."""
    cols, rows = cfg.GRID
    return (
        min(cols - 1, max(0, int(x * cols / cfg.WIDTH))),
        min(rows - 1, max(0, int(y * rows / frame_h))),
    )


def is_cut_off(box, frame_h: int) -> bool:
    """True if the box touches the left, right or bottom edge, so the feet are unreliable."""
    return box[0] < cfg.EDGE or box[2] >= cfg.WIDTH - cfg.EDGE or box[3] >= frame_h - 1 - cfg.EDGE


def assign(boxes: dict, keyframes: set, frame_h: int):
    """Zone where the track spends most frames, and its usable keyframes inside that zone."""
    zones = {
        t: zone_of(*foot(b), frame_h) for t, b in boxes.items() if not is_cut_off(b, frame_h)
    }
    if not zones:
        return None, []
    counts = Counter(zones.values())
    zone = min(counts, key=lambda z: (-counts[z], z))
    return zone, sorted(t for t in keyframes if zones.get(t) == zone)


def spread(items: list, n: int = cfg.MAX_KEYFRAMES) -> list:
    """Up to n items, evenly spread over the list."""
    if len(items) <= n:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]
