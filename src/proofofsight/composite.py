"""Cuts labelled people out of donor clips and pastes them into scored clips.

Donors and positions come from labels, sizes from labelled heights, and empty spots from background
difference. The detector is never consulted.
"""

import functools
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import config as cfg
from . import manifest, video
from .detect import check_writable
from .footage import BACKGROUND
from .labels import camera_of
from .objects import base_map, can_stand, hidden_share, hides, occupied, on_vehicle
from .trials import clips_of, real_rows, usable_zones
from .zones import foot, is_cut_off, zone_of

DONORS = cfg.WORK / "donors"
ACTIVITY = cfg.WORK / "activity"
REJECTED = cfg.ROOT / "rejected_donors.json"
LISTED = cfg.ROOT / "donors.json"
PLACEMENTS = 30
ATTEMPTS = 1000  # per placement; busy zones are rarely empty
TURN = 20  # failed spots before a donor loses this turn
DONORS_PER_ZONE = 15
SCORE_AT = (15, 30, 45)  # frames of a 60-frame window that are scored
MIDDLE = 30
ACTIVITY_STEP = 15
UPRIGHT = 2.2  # label height over width from which someone counts as standing; best of 1.8 to 2.4
STANDING = 0.8  # a donor's least height, as a share of standing people's height at that place


class Heights:
    """Expected labelled height of a person standing at a given spot, from real labels.

    On flat ground, height in pixels grows in a straight line with the foot row. So this fits a
    line through the 50 nearest standing people, near ones counting most, and reads it at the spot.
    Seated people are left out by the shape of their label; where many sit, they lower the line.
    A plain median of neighbours is wrong where labels are few or all lie to one side.
    """

    NEAREST = 50

    def __init__(self, camera: str):
        clips = clips_of(camera, "scored") + clips_of(camera, "donor")
        self.points, self.known = standing_points(camera, map(manifest.load_tracks, clips)), {}

    def at(self, x: float, y: float) -> float:
        if (x, y) not in self.known:
            self.known[x, y] = local_height(self.points, x, y, self.NEAREST)
        return self.known[x, y]


def standing_points(camera: str, clips) -> np.ndarray:
    """(foot x, foot y, height) of every standing person in these clips' tracks, once per track."""
    points = []
    for tracks in clips:
        for track in tracks:
            good = [b for t in track["keyframes"]
                    if not is_cut_off(b := track["boxes"][t], cfg.frame_height(camera))
                    and b[1] >= cfg.EDGE  # cut off at the top: not their whole height
                    and b[3] - b[1] >= UPRIGHT * (b[2] - b[0])]
            if good:
                points.append((*foot(good[len(good) // 2]), good[len(good) // 2][3] - good[len(good) // 2][1]))
    return np.array(points, float)


def local_height(points: np.ndarray, x: float, y: float, nearest: int) -> float:
    """Height at (x, y) from a robust local line through (foot x, foot y, height) points."""
    # Size changes with depth, so rows matter more than columns when choosing neighbours.
    far = np.hypot((points[:, 0] - x) / 3, points[:, 1] - y)
    order = np.argsort(far, kind="stable")[:nearest]
    near, far = points[order], far[order]
    closeness = (1 - (far / (far[-1] * 1.001 + 1e-9)) ** 3) ** 3
    sides = np.c_[np.ones(len(near)), (near[:, 0] - x) / 1000, (near[:, 1] - y) / 1000]
    trust = np.ones(len(near))
    for _ in range(8):  # people who bend or sit, and bad labels, lose their say
        weight = np.sqrt(closeness * trust)[:, None]
        line = np.linalg.lstsq(sides * weight, near[:, 2] * weight[:, 0], rcond=None)[0]
        error = near[:, 2] - sides @ line
        spread = 1.4826 * np.median(np.abs(error)) + 1e-6
        trust = np.clip(1 - (error / spread / 4.7) ** 2, 0, None) ** 2
    return float(np.clip(line[0], near[:, 2].min(), near[:, 2].max()))


def back_and_forth(n: int) -> list[int]:
    """Plays n frames forward and back to fill a 60-frame window without a jump."""
    cycle = [*range(n), *range(n - 2, 0, -1)]
    return [cycle[i % len(cycle)] for i in range(video.GOP)]


def clean(tracks: list[dict], n: int, start: int, length: int, frame_h: int, hidden) -> bool:
    """Is track n fully in view, unhidden and apart from other people for this whole stretch?

    `hidden(box)` gives the share of a box behind fixed objects.
    """
    boxes = tracks[n]["boxes"]
    if any(start + i not in boxes for i in range(length)):
        return False
    probe = [start + round(i * (length - 1) / 4) for i in range(5)]
    return not any(
        is_cut_off(boxes[t], frame_h) or hidden(boxes[t]) > 0.05
        or any(t in o["boxes"] and _covered(boxes[t], o["boxes"][t]) > 0.1
               for m, o in enumerate(tracks) if m != n)
        for t in probe
    )


def clean_stretches(tracks: list[dict], frame_h: int, hidden) -> list[dict]:
    """One clean stretch of 60, 45 or 30 frames per labelled person, from the middle outwards."""
    found = []
    for n, track in enumerate(tracks):
        boxes = track["boxes"]
        for length in (60, 45, 30):
            middle = (min(boxes) + max(boxes) - length) / 2
            starts = sorted(sorted(boxes)[::5], key=lambda s: abs(s - middle))
            start = next((s for s in starts if clean(tracks, n, s, length, frame_h, hidden)), None)
            if start is not None:
                found.append({"track": n, "start": start, "order": back_and_forth(length),
                              "stretch": [boxes[start + i] for i in range(length)]})
                break
    return found


def donor_windows(camera: str) -> list[dict]:
    """Every labelled person in the donor clips with a clean stretch, in a fixed random order."""
    rng, found = np.random.default_rng(cfg.SEED), []
    for clip in clips_of(camera, "donor"):
        for s in clean_stretches(manifest.load_tracks(clip), cfg.frame_height(camera),
                                 lambda box, c=clip: hidden_share(c, box)):
            found.append({"donor": f"{clip}#{s.pop('track')}", "clip": clip} | s)
    # Cutouts judged by eye not to show one whole person (a car door, a shred), before any scoring.
    bad = set(json.loads(REJECTED.read_text())) if REJECTED.exists() else set()
    return [found[i] for i in rng.permutation(len(found)) if found[i]["donor"] not in bad]


def listed_windows(listed: dict) -> list[dict]:
    """The exact stretches that were judged and accepted, whatever has changed in the marks since."""
    found = []
    for _, who in sorted(listed.items()):
        clip, track = who["donor"].split("#")
        boxes = manifest.load_tracks(clip)[int(track)]["boxes"]
        found.append({"donor": who["donor"], "clip": clip, "start": who["start"],
                      "order": back_and_forth(who["frames"]),
                      "stretch": [boxes[who["start"] + i] for i in range(who["frames"])]})
    return found


def _covered(box, other) -> float:
    w = min(box[2], other[2]) - max(box[0], other[0])
    h = min(box[3], other[3]) - max(box[1], other[1])
    return max(0, w) * max(0, h) / max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _crop_area(box, frame_h: int, pad: float = 0.25) -> tuple[int, int, int, int]:
    w, h = box[2] - box[0], box[3] - box[1]
    return (max(0, int(box[0] - pad * w - 4)), max(0, int(box[1] - pad * h / 2 - 4)),
            min(cfg.WIDTH, int(box[2] + pad * w + 4)), min(frame_h, int(box[3] + pad * h / 2 + 4)))


def main_piece(mask: np.ndarray) -> np.ndarray:
    """The outline without stray specks: its largest connected piece."""
    count, marks, sizes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return marks == 1 + sizes[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else mask


def mask_matches_label(mask: np.ndarray, box) -> bool:
    """Is the outline one solid person, as tall as the label, with head, middle, legs and feet?"""
    area = mask.sum()
    if area < 50 or main_piece(mask).sum() < 0.9 * area:
        return False
    ys = np.nonzero(mask.any(1))[0]
    height = box[3] - box[1]
    if (ys[-1] - ys[0]) < 0.8 * height or abs(ys[-1] - box[3]) > 0.15 * height:
        return False
    if min(part.sum() for part in np.array_split(mask[ys[0] : ys[-1] + 1], 4)) < 0.08 * area:
        return False  # a limb or the head is missing
    k = max(3, round(0.03 * height)) | 1
    solid = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return solid.sum() >= 0.85 * area  # shredded outlines fall apart here


def cut(clip: str, start: int, boxes: list, segmenter) -> list[dict] | None:
    """The person's picture and outline in each frame of a stretch, or None if they are poor."""
    images, frame_h, areas = video.stretch(clip, start, len(boxes)), cfg.frame_height(camera_of(clip)), []
    crops, inside = [], []
    for image, box in zip(images, boxes):
        x0, y0, x1, y1 = _crop_area(box, frame_h)
        areas.append((x0, y0))
        crops.append(image[y0:y1, x0:x1])
        inside.append((box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0))
    masks = segmenter.people(crops, inside)
    good = [mask_matches_label(m, b) for m, b in zip(masks, inside)]
    order = back_and_forth(len(boxes))
    if np.mean(good) < 0.9 or not all(good[order[i]] for i in SCORE_AT):
        return None
    return [{"image": c, "mask": main_piece(m), "corner": a} for c, m, a in zip(crops, masks, areas)]


def soles(pieces: list[dict]) -> list[tuple[float, float] | None]:
    """The lowest point of each outline: where that frame's lower shoe meets the ground."""
    out = []
    for p in pieces:
        rows = np.nonzero(p["mask"].any(1))[0]
        if not rows.size:
            out.append(None)  # an unscored frame can be empty
            continue
        across = np.nonzero(p["mask"][max(0, rows[-1] - max(1, rows.size // 50)) :].any(0))[0]
        out.append((float(p["corner"][0] + across.mean()), float(p["corner"][1] + rows[-1] + 1)))
    return out


def sole_gap(found: list, boxes: list) -> float:
    """How far a person's label reaches below their soles, as a share of its height.

    Labels are drawn a little loose, some more than others.
    """
    return float(np.median([(b[3] - at[1]) / (b[3] - b[1]) for at, b in zip(found, boxes) if at]))


def stands(donor: dict, heights: Heights) -> bool:
    """Is this person at standing height in all scored frames? A crouching one would be stretched."""
    return all(b[3] - b[1] >= STANDING * heights.at(*foot(b))
               for b in (donor["boxes"][i] for i in SCORE_AT))


def target_heights(camera: str, heights: Heights) -> dict[str, float]:
    """Typical height in pixels at the places where each usable zone's real people stand."""
    rows = real_rows(camera)
    return {z: float(np.median([heights.at(*foot(r["box"])) for r in rows if r["zone"] == z]))
            for z in usable_zones(camera)}


def next_donor(waiting: list[np.ndarray], kept: list[np.ndarray]) -> int | None:
    """Which stretch to try next: the first that suits the zone with the fewest donors so far.

    Each entry says, zone by zone, whether that person is tall enough. None when all are served.
    """
    if not waiting:
        return None
    have = np.sum(kept, axis=0) if kept else np.zeros(len(waiting[0]), int)
    left = np.any(waiting, axis=0)
    short = [z for z in range(len(have)) if left[z] and (have[z] < DONORS_PER_ZONE)]
    if not short:
        return None
    zone = min(short, key=lambda z: have[z])
    return next(i for i, fits in enumerate(waiting) if fits[zone])


def prepare_donors(camera: str, segmenter) -> dict:
    """Cuts out the people listed in donors.json and stores them.

    For a camera without a list, looks for people until every zone has enough who are tall enough.
    Those are candidates: each must be judged by the outline standard before being listed.
    """
    listed = json.loads(LISTED.read_text()).get(camera) if LISTED.exists() else None
    folder, heights = DONORS / camera, Heights(camera)
    check_writable(folder, cfg.SPLIT[camera])
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npz"):
        old.unlink()
    targets = target_heights(camera, heights)
    waiting = listed_windows(listed) if listed else donor_windows(camera)
    suits = [np.array([heights.at(*foot(d["stretch"][d["order"][MIDDLE]])) >= h
                       for h in targets.values()]) for d in waiting]
    kept, kept_suits, tried = [], [], 0
    while (n := (0 if waiting else None) if listed else next_donor(suits, kept_suits)) is not None:
        item, fits = waiting.pop(n), suits.pop(n)
        tried += 1
        pieces = cut(item["clip"], item["start"], item["stretch"], segmenter)
        if pieces is None:
            continue
        item["file"] = f"{len(kept):02}"
        np.savez(folder / f"{item['file']}.npz", **{
            f"{k}{i}": p[k] for i, p in enumerate(pieces) for k in ("image", "mask", "corner")
        })
        item["boxes"] = [item["stretch"][i] for i in item["order"]]
        found = soles(pieces)
        item["gap"], item["soles"] = sole_gap(found, item["stretch"]), [found[i] for i in item["order"]]
        kept.append(item)
        kept_suits.append(fits)
    (folder / "donors.json").write_text(json.dumps(kept))
    have = np.sum(kept_suits, axis=0) if kept else np.zeros(len(targets), int)
    summary = {"tried": tried, "kept": len(kept), "per_zone": dict(zip(targets, map(int, have)))}
    (folder / "summary.json").write_text(json.dumps(summary))
    print(camera, summary, flush=True)
    return summary


def load_donor(camera: str, donor: dict) -> list[dict]:
    with np.load(DONORS / camera / f"{donor['file']}.npz") as z:
        pieces = [{k: z[f"{k}{i}"] for k in ("image", "mask", "corner")}
                  for i in range(len(donor["stretch"]))]
    return [pieces[i] for i in donor["order"]]


def activity(clip: str) -> np.ndarray:
    """Where each sampled frame differs from the empty scene (every 15 frames, half size)."""
    path = ACTIVITY / f"{clip}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    ACTIVITY.mkdir(parents=True, exist_ok=True)
    scene = cv2.cvtColor(cv2.imread(str(BACKGROUND / f"{clip}.png")), cv2.COLOR_BGR2GRAY)
    size = (cfg.WIDTH // 4, scene.shape[0] // 4)
    small = cv2.resize(scene, size, interpolation=cv2.INTER_AREA).astype(np.int16)
    total = json.loads((cfg.DATA / "footage.json").read_text())[clip]["frames"]
    out = []
    for _, image in video.frames(clip, range(0, total, ACTIVITY_STEP)):
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        change = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.int16) - small
        out.append(np.abs(change - np.median(change)) > 20)
    np.save(path, np.array(out))
    return np.array(out)


def is_empty(clip: str, start: int, boxes: list) -> bool:
    """No movement and no labelled person along the whole path during the window."""
    if any(occupied(clip, boxes[i]) for i in SCORE_AT):
        return False
    moving = activity(clip)
    for i in range(0, video.GOP + 1, ACTIVITY_STEP):
        n = (start + i) // ACTIVITY_STEP
        if n >= len(moving):
            return False
        box = boxes[min(i, video.GOP - 1)]
        x1, y1, x2, y2 = (max(0, int(v) // 4) for v in box)
        part = moving[n, y1 : y2 + 1, x1 : x2 + 1]
        if part.size == 0 or part.mean() > 0.05:
            return False
    for track in _tracks(clip):
        for i in SCORE_AT:
            other = track["boxes"].get(start + i)
            if other and _covered(boxes[i], other) > 0.1:
                return False
    return True


_cache: dict = {}


def _tracks(clip: str) -> list[dict]:
    if clip not in _cache:
        _cache[clip] = manifest.load_tracks(clip)
    return _cache[clip]


def moved_path(donor: dict, x: float, y: float, scale: float) -> list[tuple]:
    """The donor's labelled boxes, scaled about its middle foot point and moved to (x, y)."""
    fx, fy = foot(donor["boxes"][MIDDLE])
    return [((b[0] - fx) * scale + x, (b[1] - fy) * scale + y,
             (b[2] - fx) * scale + x, (b[3] - fy) * scale + y) for b in donor["boxes"]]


def planted(donor: dict, x: float, y: float, scale: float, lower: float) -> list[tuple]:
    """Where the pasted person's soles touch the ground in the scored frames."""
    fx, fy = foot(donor["boxes"][MIDDLE])
    return [((at[0] - fx) * scale + x, (at[1] - fy) * scale + y + lower)
            for at in (donor["soles"][i] for i in SCORE_AT)]


@functools.lru_cache(maxsize=None)
def real_feet(clip: str) -> np.ndarray:
    """Every labelled foot point of a clip, in all its frames."""
    points = [foot(b) for t in manifest.load_tracks(clip) for b in t["boxes"].values()]
    return np.array(points, float).reshape(-1, 2)


def free_ground(clip: str, x: float, y: float, tall: float) -> bool:
    """Could someone this tall stand here in this clip?

    Not on a closed door or wall. Where a parked vehicle covers the spot, the picture does not show
    whether the ground is under it or behind it, so a real person must have been labelled there in
    the same clip, within a tenth of their height.
    """
    if not can_stand(clip, x, y):
        return False
    if not on_vehicle(clip, x, y):
        return True
    feet = real_feet(clip)
    return bool((np.hypot(feet[:, 0] - x, feet[:, 1] - y) <= 0.1 * tall).any())


def plan(camera: str) -> tuple[list[dict], dict]:
    """30 placements per usable zone, spread over the zone's suitable donors."""
    rng = np.random.default_rng([cfg.SEED, int(camera[1:])])
    heights, rows = Heights(camera), real_rows(camera)
    donors = [d for d in json.loads((DONORS / camera / "donors.json").read_text())
              if stands(d, heights)]
    clips, frame_h = clips_of(camera, "scored"), cfg.frame_height(camera)
    lengths = json.loads((cfg.DATA / "footage.json").read_text())
    sizes = [d["boxes"][MIDDLE][3] - d["boxes"][MIDDLE][1] for d in donors]
    usual = float(np.median([d["gap"] for d in donors]))  # real labels here end this far below soles
    out, notes, used = [], {}, set()
    for zone in usable_zones(camera):
        spots = {}
        for r in rows:
            if r["zone"] == zone and can_stand(r["clip"], *foot(r["box"])):
                spots.setdefault(r["unit"], []).append(foot(r["box"]))
        spots = list(spots.values())
        made, order, failed = 0, [], {}
        for _ in range(PLACEMENTS * ATTEMPTS if spots else 0):  # no spots: only closed doors here
            if made == PLACEMENTS:
                break
            options = spots[rng.integers(len(spots))]
            x, y = options[rng.integers(len(options))]
            if not order:
                order, failed = list(rng.permutation(len(donors))), {}
            wanted = heights.at(x, y)
            # Everyone gets the real height at the new spot. Whether they looked tall or short
            # where they were filmed is not carried over: seated neighbours there distort it.
            # Next donor in the shuffled order who would be shrunk, never enlarged.
            pick = next((d for d in order if wanted <= sizes[d]), None)
            if pick is None:
                order = []
                continue
            scale = wanted / sizes[pick]
            failed[pick] = failed.get(pick, 0) + 1
            if failed[pick] >= TURN:  # e.g. someone who walks too far to stay inside this zone
                order.remove(pick)
            path = moved_path(donors[pick], x, y, scale)
            if any(is_cut_off(path[i], frame_h) or zone_of(*foot(path[i]), frame_h) != tuple(
                    map(int, zone.split(","))) for i in SCORE_AT):
                continue
            clip = clips[rng.integers(len(clips))]
            lower = (donors[pick]["gap"] - usual) * sizes[pick] * scale
            if not all(free_ground(clip, *at, wanted)
                       for at in planted(donors[pick], x, y, scale, lower)):
                continue
            start = int(rng.integers(lengths[clip]["frames"] // video.GOP - 1)) * video.GOP
            if (clip, start) in used or not is_empty(clip, start, path):
                continue
            used.add((clip, start))
            if pick in order:
                order.remove(pick)
            made += 1
            out.append({"kind": "synthetic", "camera": camera, "zone": zone, "clip": clip,
                        "start": start, "donor": donors[pick]["donor"],
                        "file": donors[pick]["file"], "x": x, "y": y, "scale": scale,
                        "lower": lower,
                        "unit": f"{camera}/{zone}/{made:02}", "donor_height": sizes[pick]})
        mine = [p for p in out if p["zone"] == zone]
        notes[zone] = {"placements": made, "donors": len({p["donor"] for p in mine})}
    return out, notes


def _light(clip: str, box) -> float:
    """Brightness of the empty scene around someone's lower body."""
    scene = cv2.imread(str(BACKGROUND / f"{clip}.png"), cv2.IMREAD_GRAYSCALE)
    w, h = box[2] - box[0], box[3] - box[1]
    y1, y2 = int(max(0, box[1] + h / 2)), int(min(scene.shape[0], box[3] + h * 0.1))
    x1, x2 = int(max(0, box[0] - w / 2)), int(min(scene.shape[1], box[2] + w / 2))
    return float(np.median(scene[y1:y2, x1:x2])) if y2 > y1 and x2 > x1 else 128.0


def light_gain(target: float, source: float) -> float:
    return float(np.clip(((target + 8) / (source + 8)) ** 0.5, 0.5, 1.8))


def blend(image: np.ndarray, piece: dict, anchor, x: float, y: float, scale: float, gain: float,
          bases: np.ndarray) -> tuple[np.ndarray, list | None]:
    """Pastes one cutout. `anchor` is the donor point that lands on (x, y).

    Returns the new image and the person's full-body box, measured before anything hides them.
    """
    h, w = piece["mask"].shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    whole, box3 = piece["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)
    inner = cv2.erode(whole, box3)
    # Parts too thin to have an inside, such as a distant arm, keep their own colour.
    solid = (inner | (whole & (1 - cv2.dilate(inner, box3)))).astype(np.float32)
    colour = piece["image"].astype(np.float32)
    # The outline's rim and everything outside it take nearby person colour, so that no donor
    # scenery bleeds in. The outline itself is not trimmed: small people would lose their limbs.
    weight = cv2.GaussianBlur(solid, (0, 0), 3)[..., None]
    smooth = cv2.GaussianBlur(colour * solid[..., None], (0, 0), 3) / np.maximum(weight, 1e-3)
    colour = np.where(solid[..., None] > 0, colour, smooth)
    colour = cv2.resize(colour, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(whole.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    # Shrinking sharpens a picture; restore the camera's own softness.
    soft = 0.8 * max(0.0, 1 - scale * scale) ** 0.5
    if soft > 0.2:
        colour = cv2.GaussianBlur(colour, (0, 0), soft)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.6, soft))
    left = round((piece["corner"][0] - anchor[0]) * scale + x)
    top = round((piece["corner"][1] - anchor[1]) * scale + y)
    body = alpha > 0.5
    if not body.any():
        return image, None
    ys, xs = np.nonzero(body.any(1))[0], np.nonzero(body.any(0))[0]
    box = [int(left + xs[0]), int(top + ys[0]), int(left + xs[-1] + 1), int(top + ys[-1] + 1)]
    box[1] = max(0, box[1])  # real labels end at the top of the picture too
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(image.shape[1], left + size[0]), min(image.shape[0], top + size[1])
    if x2 <= x1 or y2 <= y1:
        return image, box
    part = (slice(y1 - top, y2 - top), slice(x1 - left, x2 - left))
    seen = alpha[part] * ~hides(bases[y1:y2, x1:x2], y)
    out = image.copy()
    under = out[y1:y2, x1:x2].astype(np.float32)
    mixed = under + seen[..., None] * (np.clip(colour[part] * gain, 0, 255) - under)
    out[y1:y2, x1:x2] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out, box


def synthesise(placement: dict) -> tuple[list[dict], list[np.ndarray]]:
    """Builds one placement's window and returns its scored frames after re-encoding."""
    p, camera = placement, placement["camera"]
    donor = next(d for d in json.loads((DONORS / camera / "donors.json").read_text())
                 if d["file"] == p["file"])
    if donor["donor"] != p["donor"]:
        raise ValueError(f"{p['unit']}: the donors were cut again after this plan was made")
    pieces, bases = load_donor(camera, donor), base_map(p["clip"])
    path = moved_path(donor, p["x"], p["y"], p["scale"])
    gain = light_gain(_light(p["clip"], path[MIDDLE]), _light(donor["clip"], donor["boxes"][MIDDLE]))
    images, boxes = video.window_at(p["clip"], p["start"]), {}
    for i, piece in enumerate(pieces):
        # Puts the soles where real soles are, however loosely this donor's own label was drawn.
        fx, fy = foot(donor["boxes"][i])
        anchor = (fx, fy - p["lower"] / p["scale"])
        images[i], boxes[i] = blend(images[i], piece, anchor, *foot(path[i]),
                                    p["scale"], gain, bases)
    keep = [i for i in SCORE_AT if boxes[i]]
    rows = [{k: p[k] for k in ("kind", "camera", "zone", "clip", "unit", "donor")}
            | {"frame": p["start"] + i, "box": boxes[i], "foot_row": foot(path[i])[1]} for i in keep]
    return rows, video.reencode(images, keep)


def run_placements(placements: list[dict], detector, work=synthesise, workers: int = 5,
                   changes=None) -> list[dict]:
    """Builds windows in parallel and scores their frames as they arrive.

    `changes` maps a result name to an edit made just before detection (None for no edit).
    """
    out, changes = [], changes or {"detections": None}
    with ProcessPoolExecutor(workers) as pool:
        for begin in range(0, len(placements), 32):
            rows, frames = [], []
            for some, images in pool.map(work, placements[begin : begin + 32]):
                rows.extend(some)
                frames.extend(images)
            for clip in sorted({r["clip"] for r in rows}):
                index = [i for i, r in enumerate(rows) if r["clip"] == clip]
                for name, change in changes.items():
                    images = [change(frames[i]) if change else frames[i] for i in index]
                    for i, found in zip(index, detector(clip, images)):
                        rows[i][name] = found
            out.extend(rows)
    return out
