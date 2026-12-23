"""Real people to score, and the raw result files every reported number is computed from.

A raw file holds one JSON row per scored frame: which person, where they are, and every person
detection in that frame.
"""

import json
import queue
import threading
from collections import defaultdict

from . import config as cfg
from . import manifest, video
from .detect import Detector, confident
from .labels import camera_of
from .zones import assign, is_hit, spread

RAW = cfg.DATA / "raw"


def usable_zones(camera: str, cameras: dict | None = None) -> dict[str, dict]:
    info = (cameras or manifest.load()["cameras"])[camera]
    return {z: v for z, v in info["zones"].items() if v["usable"]}


def clips_of(camera: str, role: str) -> list[str]:
    return [c["clip"] for c in manifest.load()["cameras"][camera]["clips"] if c["role"] == role]


def real_rows(camera: str) -> list[dict]:
    """Up to 5 keyframes for each track of the camera's usable zones, from scored clips."""
    zones, rows = usable_zones(camera), []
    for clip in clips_of(camera, "scored"):
        for n, track in enumerate(manifest.load_tracks(clip)):
            zone, keys = assign(track["boxes"], set(track["keyframes"]), cfg.frame_height(camera))
            name = zone and f"{zone[0]},{zone[1]}"
            if name in zones:
                rows += [
                    {"kind": "real", "camera": camera, "zone": name, "unit": f"{clip}#{n}",
                     "clip": clip, "frame": k, "box": list(track["boxes"][k])}
                    for k in spread(keys)
                ]
    return rows


def _prefetch(items, size: int):
    """Runs an iterator in a thread, so decoding continues while the GPU works."""
    done, line = object(), queue.Queue(size)

    def work():
        try:
            for item in items:
                line.put(item)
            line.put(done)
        except BaseException as error:  # handed to the reader below
            line.put(error)

    threading.Thread(target=work, daemon=True).start()
    while (item := line.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


def detect_original(rows: list[dict], detector: Detector, changes=None) -> list[dict]:
    """Adds detections from the original video frames.

    `changes` maps a result name to an edit made just before detection (None for no edit).
    """
    changes = changes or {"detections": None}
    by_clip = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_clip[row["clip"]][row["frame"]].append(row)
    for clip, wanted in by_clip.items():
        batch = []

        def flush():
            for name, change in changes.items():
                images = [change(i) if change else i for _, i in batch]
                for (number, _), found in zip(batch, detector(clip, images)):
                    for row in wanted[number]:
                        row[name] = found
            batch.clear()

        for item in _prefetch(video.frames(clip, wanted), 32):
            batch.append(item)
            if len(batch) == detector.batch:
                flush()
        if batch:
            flush()
    return rows


def save(rows: list[dict], split: str, name: str) -> None:
    for row in rows:
        if cfg.SPLIT[camera_of(row["clip"])] not in (split, "reserve" if split == "held_out" else split):
            raise ValueError(f"{row['clip']} does not belong in {split}")
    path = RAW / split / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def load(split: str, name: str) -> list[dict]:
    return [json.loads(line) for line in (RAW / split / f"{name}.jsonl").open()]


def with_hits(rows: list[dict], threshold: float = cfg.IOU_HIT, name: str = "detections") -> list[dict]:
    return [r | {"hit": is_hit(r["box"], confident(r[name]), threshold)} for r in rows]
