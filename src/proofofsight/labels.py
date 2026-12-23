"""Reads MEVA person tracks from KPF label files, merges duplicates and links continuations."""

import re
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import config as cfg
from .zones import iou

# The two label sets spell KPF differently: {'geom': {'g0': '1 2 3 4', ...}} and
# { geom: {id1: 5, g0: 1 2 3 4, ...} }, with keys in either order.
_Q = r"""['"]?"""
_BOX = re.compile(rf"\bg0{_Q}: *{_Q}(-?[\d.]+) (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)")
_ID = re.compile(rf"\bid1{_Q}: *{_Q}(-?\d+)")
_FRAME = re.compile(rf"\bts0{_Q}: *{_Q}(\d+)")
_KEY = re.compile(rf"\bkeyframe{_Q}: *{_Q}true", re.I)
_CLASS = re.compile(rf"\bcset3{_Q}: *\{{ *{_Q}(\w+)")


@dataclass
class Track:
    boxes: dict = field(default_factory=dict)  # frame number -> box
    keyframes: set = field(default_factory=set)
    ids: tuple = ()


def parse_types(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        i, c = _ID.search(line), _CLASS.search(line)
        if i and c:
            out[i[1]] = c[1]
    return out


def parse_geom(text: str, keep: set[str]) -> dict[str, Track]:
    tracks: dict[str, Track] = {}
    for line in text.splitlines():
        if "g0" not in line:
            continue
        i, b, t = _ID.search(line), _BOX.search(line), _FRAME.search(line)
        if not (i and b and t):
            raise ValueError(f"unreadable label line: {line[:200]}")
        if i[1] not in keep:
            continue
        track = tracks.setdefault(i[1], Track(ids=(i[1],)))
        frame = int(t[1])
        track.boxes[frame] = tuple(int(float(v)) for v in b.groups())
        if _KEY.search(line):
            track.keyframes.add(frame)
    return tracks


def _join(tracks: list[Track], pairs) -> list[Track]:
    parent = list(range(len(tracks)))

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        parent[root(a)] = root(b)
    groups = defaultdict(list)
    for i, track in enumerate(tracks):
        groups[root(i)].append(track)
    out = []
    for members in groups.values():
        joined = Track(ids=tuple(i for m in members for i in m.ids))
        for m in members:
            for t, box in m.boxes.items():
                # A hand-drawn keyframe box beats an interpolated one.
                if t not in joined.boxes or (t in m.keyframes and t not in joined.keyframes):
                    joined.boxes[t] = box
            joined.keyframes |= m.keyframes
        out.append(joined)
    return out


def merge_duplicates(tracks: list[Track]) -> list[Track]:
    """Merges tracks that lie on top of each other: one person labelled for two activities."""
    frames = defaultdict(list)
    for i, track in enumerate(tracks):
        for t, box in track.boxes.items():
            if t % 5 == 0:
                frames[t].append((i, box))
    overlaps = defaultdict(list)
    for present in frames.values():
        for n, (i, a) in enumerate(present):
            for j, b in present[:n]:
                overlaps[min(i, j), max(i, j)].append(iou(a, b))
    return _join(tracks, [p for p, v in overlaps.items() if np.median(v) >= cfg.DUPLICATE_IOU])


def link_consecutive(tracks: list[Track]) -> list[Track]:
    """Joins a track to the one continuing it within a second. Ambiguous cases stay apart."""
    starts = sorted((min(t.boxes), i) for i, t in enumerate(tracks))
    pairs = []
    for i, track in enumerate(tracks):
        end = max(track.boxes)
        last, earlier = track.boxes[end], track.boxes.get(end - 10)
        for start, j in starts:
            if j == i or not 0 < start - end <= cfg.LINK_GAP:
                continue
            first = tracks[j].boxes[start]
            moved = last
            if earlier:
                k = (start - end) / 10
                moved = tuple(x + (x - y) * k for x, y in zip(last, earlier))
            ratio = (first[3] - first[1]) / max(1, last[3] - last[1])
            if (
                cfg.LINK_HEIGHT[0] <= ratio <= cfg.LINK_HEIGHT[1]
                and max(iou(last, first), iou(moved, first)) >= cfg.LINK_IOU
            ):
                pairs.append((i, j))
    before, after = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    return _join(tracks, [(a, b) for a, b in pairs if before[a] == 1 and after[b] == 1])


def person_tracks(geom: str, types: str) -> tuple[list[Track], dict]:
    people = {i for i, c in parse_types(types).items() if c == "person"}
    raw = list(parse_geom(geom, people).values())
    merged = merge_duplicates(raw)
    linked = link_consecutive(merged)
    return linked, {"raw": len(raw), "merged": len(merged), "linked": len(linked)}


def camera_of(clip: str) -> str:
    return clip.split(".")[-1]


def read_archive(path, want):
    """Yields (clip, geom text, types text) for clips where want(clip) is true."""
    waiting: dict[str, dict[str, str]] = defaultdict(dict)
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            name = member.name.rsplit("/", 1)[-1]
            for kind in ("geom", "types"):
                clip = name.removesuffix(f".{kind}.yml")
                if clip == name or not want(clip):
                    continue
                waiting[clip][kind] = archive.extractfile(member).read().decode()
                if len(waiting[clip]) == 2:
                    parts = waiting.pop(clip)
                    yield clip, parts["geom"], parts["types"]
    if waiting:
        raise ValueError(f"{path}: incomplete labels for {sorted(waiting)[:3]}")
