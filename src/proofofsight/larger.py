"""The larger held-out layout: up to 8 scored clips per camera, and more donors where they were short.

Labels only. Clips already chosen keep their roles. Extra scored clips follow the manifest's own rule
(fill the most zones up to 20 tracks), ties going to the clip with more tracks. Extra donor clips go
to the cameras short of donors: each time the one that brings zones closest to 8 expected donors, at
the cutout acceptance measured on that camera. EXTRA_DONORS says how many: adding stopped once
another clip brought less than about 0.1 usable zones. G341 gets no clips (3% of its cutouts pass).
Run once: python -m proofofsight.larger
"""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import composite, manifest
from . import config as cfg
from .labels import camera_of, person_tracks, read_archive
from .objects import base_map, hidden_share, hides
from .trials import clips_of
from .zones import assign, foot, spread

SCORED = 8
EXTRA_DONORS = {"G638": 8, "G331": 3, "G505": 1}
ENOUGH = 8
CAMERAS = tuple(c for c in cfg.HELD_OUT if c != "G341")


def zone_counts(names, clips) -> Counter:
    return Counter(zone for c in names for zone, _ in clips[c])


def more_scored(now: list[str], spare: list[str], clips: dict) -> list[str]:
    """The current scored clips, then the spare ones that fill the most zones."""
    chosen = list(now)
    while len(chosen) < SCORED and (rest := [c for c in spare if c not in chosen]):
        chosen.append(max(rest, key=lambda c: (
            sum(min(cfg.MIN_TRACKS, v) for v in zone_counts([*chosen, c], clips).values()), len(clips[c]))))
    return chosen


def more_donors(have: np.ndarray, rate: float, tall: dict[str, np.ndarray], n: int) -> list[str]:
    """n clips that bring zones closest to ENOUGH expected donors.

    `tall` says for each clip which of its cleanly visible people are tall enough for which zone.
    """
    expected, chosen = have.astype(float), []
    for _ in range(n):
        gain = lambda c: float((np.minimum(ENOUGH, expected + rate * tall[c].sum(0))
                                - np.minimum(ENOUGH, expected)).sum())
        chosen.append(max((c for c in sorted(tall) if c not in chosen), key=gain))
        expected = expected + rate * tall[chosen[-1]].sum(0)
    return chosen


def _read(job) -> dict:
    path, names = job
    return {clip: [{"boxes": t.boxes, "keyframes": sorted(t.keyframes)} for t in person_tracks(geom, types)[0]]
            for clip, geom, types in read_archive(path, lambda c: c in names)}


def _middles(camera: str, clip: str, tracks: list, hidden) -> list:
    """The middle box of everyone who could be cut out, and which track it is."""
    return [(f"{clip}#{s['track']}", s["stretch"][s["order"][composite.MIDDLE]], s["stretch"][len(s["stretch"]) // 2])
            for s in composite.clean_stretches(tracks, cfg.frame_height(camera), hidden)]


def _hidden_by_first_layout(camera: str):
    """Spare clips have no marks of their own yet, so the marks of the first scored clip serve."""
    bases = base_map(clips_of(camera, "scored")[0])

    def hidden(box) -> float:
        x1, y1, x2, y2 = (max(0, round(v)) for v in box)
        part = bases[y1:y2, x1:x2]
        return float(hides(part, box[3]).mean()) if part.size else 0.0

    return hidden


def _donor_clips(camera: str, scored: list[str], tracks: dict, zones: list[str]) -> list[str]:
    get = lambda c: tracks[c] if c in tracks else manifest.load_tracks(c)
    donor_clips, spare = clips_of(camera, "donor"), [c for c in tracks if camera_of(c) == camera and c not in scored]
    points = composite.standing_points(camera, [get(c) for c in scored + donor_clips])
    feet = defaultdict(list)
    for clip in scored:
        for t in get(clip):
            zone, keys = assign(t["boxes"], set(t["keyframes"]), cfg.frame_height(camera))
            if zone:
                feet[f"{zone[0]},{zone[1]}"] += [foot(t["boxes"][k]) for k in spread(keys)]
    need = np.array([np.median([composite.local_height(points, *f, composite.Heights.NEAREST) for f in feet[z]]) for z in zones])
    old = [m for c in donor_clips for m in _middles(camera, c, get(c), lambda b, c=c: hidden_share(c, b))]
    kept = {d["donor"] for d in json.loads(composite.LISTED.read_text())[camera].values()}
    have = np.sum([box[3] - box[1] >= need for who, box, _ in old if who in kept], axis=0)
    hidden = _hidden_by_first_layout(camera)
    tall = {c: np.array([b[3] - b[1] >= need for _, _, b in _middles(camera, c, tracks[c], hidden)]).reshape(-1, len(zones))
            for c in spare}
    return more_donors(have, len(kept) / len(old), tall, EXTRA_DONORS[camera])


def main() -> None:
    plan = manifest.load()
    if any(sum(c["role"] == "scored" for c in plan["cameras"][k]["clips"]) >= SCORED for k in CAMERAS):
        raise SystemExit("the larger layout is already in the manifest")
    archives = sorted(manifest.LABELS.glob("*.tar.gz"), key=lambda p: -p.stat().st_size)
    clips, source = {}, {}
    with ProcessPoolExecutor(8) as pool:
        videos = {k: v for day in pool.map(manifest.list_videos, cfg.DATES) for k, v in day.items()}
        for path, (found, _) in zip(archives, pool.map(manifest.summarise, archives)):
            clips.update(found)
            source.update(dict.fromkeys(found, str(path)))
        chosen, jobs = {}, defaultdict(set)
        for camera in CAMERAS:
            used = {c["clip"] for c in plan["cameras"][camera]["clips"]}
            spare = sorted(c for c, rows in clips.items() if camera_of(c) == camera and rows and c not in used and c in videos)
            chosen[camera] = more_scored(clips_of(camera, "scored"), spare, clips)
            for c in spare if camera in EXTRA_DONORS else chosen[camera][len(clips_of(camera, "scored")):]:
                jobs[source[c]].add(c)
        tracks = {c: t for part in pool.map(_read, jobs.items()) for c, t in part.items()}
        added, save = {}, defaultdict(set)
        for camera, scored in chosen.items():
            info, counts = plan["cameras"][camera], zone_counts(scored, clips)
            zones = [f"{z[0]},{z[1]}" for z in sorted(counts) if counts[z] >= cfg.MIN_TRACKS]
            donors = _donor_clips(camera, scored, tracks, zones) if camera in EXTRA_DONORS else []
            new = [(c, "scored") for c in scored if c not in clips_of(camera, "scored")] + [(c, "donor") for c in donors]
            info["clips"] += [{"clip": c, "role": role, "added": True, **videos[c]} for c, role in new]
            everyone = [h for c in info["clips"] if c["role"] == "donor" for _, h in clips[c["clip"]]]
            info["zones"] = {}
            for z in zones:
                median = float(np.median([h for c in scored for y, h in clips[c] if f"{y[0]},{y[1]}" == z]))
                tall = sum(h >= median for h in everyone)
                info["zones"][z] = {"tracks": counts[tuple(map(int, z.split(",")))], "median_height": median,
                                    "donors_tall_enough": tall, "usable": tall >= cfg.MIN_DONORS}
            added[camera] = new
            for c, _ in new:
                save[source[c]].add(c)
        total = sum(c["size"] for v in plan["cameras"].values() for c in v["clips"])
        if total > cfg.DOWNLOAD_CAP:
            raise SystemExit(f"{total / 1e9:.2f} GB would exceed the download cap")
        list(pool.map(manifest._save_tracks, save.items()))
    cfg.MANIFEST.write_text(json.dumps(plan, indent=1) + "\n")
    for camera, new in added.items():
        zones = plan["cameras"][camera]["zones"]
        print(camera, dict(Counter(r for _, r in new)), len(zones), "zones;", sum(z["usable"] for z in zones.values()), "usable by label count")
    print(f"{total / 1e9:.2f} GB in all")


if __name__ == "__main__":
    main()
