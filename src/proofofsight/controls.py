"""Three checks on the pasting itself, plus the blur and darkening used by the secondary test.

Placebo: scenery patches the size of a person, pasted with the same blending and re-encoding.
Identity: real people cut out, removed and pasted back where they stood.
Re-encoded: real people in windows that were re-encoded without any edit.
"""

import functools
import json

import cv2
import numpy as np

from . import config as cfg
from . import manifest, video
from .composite import MIDDLE, Heights, blend, clean, cut, is_empty
from .detect import check_writable
from .footage import BACKGROUND
from .objects import base_map, hidden_share
from .trials import clips_of, real_rows, usable_zones
from .zones import foot, is_cut_off, zone_of

PLACEBO_PER_ZONE = {"development": 36, "held_out": 18}  # at least 1,000 in total
IDENTITY_PER_ZONE = {"development": 10}  # held-out: everyone whom the labels allow
IDENTITY_WINDOWS = {"development": 1}  # held-out: up to 2 moments per person
APART = 150  # frames (5 seconds) from the start of one moment to the next
REENCODED_PER_ZONE = 20
WIDTH_PER_HEIGHT = 0.4
BLUR_SIGMA = 2.0
DARKER = 0.35
STRONG_BLUR_SIGMA = 8.0  # these two were chosen by levels.py, on development cameras' real people
STRONG_DARKER = 0.06


def blurred(image: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def darkened(image: np.ndarray, share: float = DARKER) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=share)


SECONDARY = {
    "blurred": blurred,
    "strongly_blurred": functools.partial(blurred, sigma=STRONG_BLUR_SIGMA),
    "darkened": darkened,
    "strongly_darkened": functools.partial(darkened, share=STRONG_DARKER),
}
CHANGES = {"detections": None} | SECONDARY


def _name(zone) -> str:
    return f"{zone[0]},{zone[1]}"


def plan_placebo(camera: str) -> list[dict]:
    """Person-sized scenery patches at empty spots where real people stand, zone by zone."""
    rng = np.random.default_rng([cfg.SEED, 1, int(camera[1:])])
    heights, rows, clips = Heights(camera), real_rows(camera), clips_of(camera, "scored")
    sources, frame_h = clips_of(camera, "donor"), cfg.frame_height(camera)
    facts, out = json.loads((cfg.DATA / "footage.json").read_text()), []
    wanted = PLACEBO_PER_ZONE[cfg.SPLIT[camera]]
    for zone in usable_zones(camera):
        spots = [foot(r["box"]) for r in rows if r["zone"] == zone]
        made = 0
        for _ in range(wanted * 60):
            if made == wanted:
                break
            x, y = spots[rng.integers(len(spots))]
            h = heights.at(x, y)
            w = h * WIDTH_PER_HEIGHT
            box = [round(x - w / 2), round(y - h), round(x + w / 2), round(y)]
            if is_cut_off(box, frame_h) or _name(zone_of(*foot(box), frame_h)) != zone:
                continue
            clip = clips[rng.integers(len(clips))]
            start = int(rng.integers(facts[clip]["frames"] // video.GOP - 1)) * video.GOP
            if not is_empty(clip, start, [box] * video.GOP):
                continue
            source = sources[rng.integers(len(sources))]
            corner = [int(rng.integers(0, cfg.WIDTH - w)), int(rng.integers(0, frame_h - h))]
            made += 1
            out.append({"camera": camera, "zone": zone, "clip": clip, "start": start, "box": box,
                        "source": source, "corner": corner, "unit": f"{camera}/{zone}/{made:02}"})
    return out


def _pair(p: dict, box, edited, plain, kind: str) -> tuple[list[dict], list[np.ndarray]]:
    """The same frame from the edited window and from the re-encoded, unedited one."""
    row = {k: p[k] for k in ("camera", "zone", "clip", "unit")}
    row |= {"frame": p["start"] + MIDDLE, "box": [float(v) for v in box]}
    row["box"][1] = max(0.0, row["box"][1])  # real labels end at the top of the picture too
    return ([row | {"kind": kind}, row | {"kind": "unedited"}],
            video.reencode(edited, [MIDDLE]) + video.reencode(plain, [MIDDLE]))


def make_placebo(p: dict) -> tuple[list[dict], list[np.ndarray]]:
    x1, y1, x2, y2 = p["box"]
    w, h, pad = x2 - x1, y2 - y1, 6
    scene = cv2.imread(str(BACKGROUND / f"{p['source']}.png"))
    left, top = p["corner"]
    crop = scene[max(0, top - pad) : top + h + pad, max(0, left - pad) : left + w + pad]
    corner = (max(0, left - pad), max(0, top - pad))
    mask = np.zeros(crop.shape[:2], bool)
    mask[top - corner[1] : top - corner[1] + h, left - corner[0] : left - corner[0] + w] = True
    piece = {"image": crop, "mask": mask, "corner": corner}
    plain, bases = video.window_at(p["clip"], p["start"]), base_map(p["clip"])
    feet = ((x1 + x2) / 2, y2)
    edited = [blend(i, piece, (left + w / 2, top + h), *feet, 1.0, 1.0, bases)[0] for i in plain]
    return _pair(p, p["box"], edited, plain, "placebo")


def identity_choices(camera: str) -> list[dict]:
    """Windows of real people in scored clips who meet the donor rules, in a fixed random order."""
    most = IDENTITY_WINDOWS.get(cfg.SPLIT[camera], 2)
    rng, frame_h = np.random.default_rng([cfg.SEED, 2, int(camera[1:])]), cfg.frame_height(camera)
    facts, found = json.loads((cfg.DATA / "footage.json").read_text()), []
    zones, length = usable_zones(camera), MIDDLE + 1
    for clip in clips_of(camera, "scored"):
        tracks = manifest.load_tracks(clip)
        for n, track in enumerate(tracks):
            boxes = track["boxes"]
            last, begun = min(max(boxes) - length + 1, facts[clip]["frames"] - video.GOP), []
            for start in range(-(-min(boxes) // video.GOP) * video.GOP, last + 1, video.GOP):
                if begun and start < begun[-1] + APART:
                    continue
                if not clean(tracks, n, start, length, frame_h, lambda b: hidden_share(clip, b)):
                    continue
                path = [boxes[start + i] for i in range(length)]
                zone = _name(zone_of(*foot(path[-1]), frame_h))
                if zone in zones:
                    found.append({"camera": camera, "zone": zone, "clip": clip, "start": start,
                                  "path": path, "unit": f"{clip}#{n}"})
                    begun.append(start)
                    if len(begun) == most:
                        break
    return [found[i] for i in rng.permutation(len(found))]


def cut_identity(camera: str, segmenter) -> list[dict]:
    """Cuts out real people, up to the limit per zone if there is one, with the donor outline check."""
    limit = IDENTITY_PER_ZONE.get(cfg.SPLIT[camera], np.inf)
    folder, out, have = cfg.WORK / "identity" / camera, [], {}
    check_writable(folder, cfg.SPLIT[camera])
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npz"):
        old.unlink()
    for p in identity_choices(camera):
        if have.get(p["zone"], 0) >= limit:
            continue
        pieces = cut(p["clip"], p["start"], p["path"], segmenter)
        if pieces is None:
            continue
        have[p["zone"]] = have.get(p["zone"], 0) + 1
        p["file"] = str(folder / f"{len(out):03}.npz")
        np.savez(p["file"], **{f"{k}{i}": q[k] for i, q in enumerate(pieces)
                               for k in ("image", "mask", "corner")})
        out.append(p)
    (folder / "chosen.json").write_text(json.dumps(out))
    print(camera, "identity people", len(out), have, flush=True)
    return out


def make_identity(p: dict) -> tuple[list[dict], list[np.ndarray]]:
    """Removes each person (background shows instead), then pastes them back in place."""
    plain = video.window_at(p["clip"], p["start"])
    scene, edited = cv2.imread(str(BACKGROUND / f"{p['clip']}.png")), list(plain)
    nothing = np.zeros(scene.shape[:2], np.int32)  # the cutout already excludes what hides them
    with np.load(p["file"]) as z:
        for i, box in enumerate(p["path"]):
            piece = {k: z[f"{k}{i}"] for k in ("image", "mask", "corner")}
            x, y = (int(v) for v in piece["corner"])
            h, w = piece["mask"].shape
            gone = cv2.dilate(piece["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            image = plain[i].copy()
            image[y : y + h, x : x + w][gone] = scene[y : y + h, x : x + w][gone]
            feet = foot(box)
            edited[i] = blend(image, piece, feet, *feet, 1.0, 1.0, nothing)[0]
    return _pair(p, p["path"][MIDDLE], edited, plain, "identity")


def plan_reencoded(camera: str) -> list[dict]:
    """One keyframe each for up to 20 real tracks per zone, for recall after re-encoding."""
    rng = np.random.default_rng([cfg.SEED, 3, int(camera[1:])])
    facts, by_zone = json.loads((cfg.DATA / "footage.json").read_text()), {}
    for row in real_rows(camera):
        if row["frame"] // video.GOP * video.GOP + video.GOP <= facts[row["clip"]]["frames"]:
            by_zone.setdefault(row["zone"], {}).setdefault(row["unit"], []).append(row)
    out = []
    for units in by_zone.values():
        for u in rng.permutation(sorted(units))[:REENCODED_PER_ZONE]:
            out.append(units[u][rng.integers(len(units[u]))] | {"kind": "reencoded"})
    return out


def make_reencoded(row: dict) -> tuple[list[dict], list[np.ndarray]]:
    start = row["frame"] // video.GOP * video.GOP
    return [row], video.reencode(video.window_at(row["clip"], start), [row["frame"] - start])
