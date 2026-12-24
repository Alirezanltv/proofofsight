"""Adds donor clips where a zone has too few people tall enough to be pasted without enlarging.

Uses labels and hand-marked scenery only. Scored clips never change. Run once, after objects.json
exists and before any donor is cut out: python -m proofofsight.more_donors
G505 and G506 joined later and got the same rule within what was left of the 20 GB:
python -m proofofsight.more_donors G505 G506
"""

import functools
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from . import manifest
from .composite import Heights, clean_stretches, donor_windows
from .labels import camera_of, person_tracks, read_archive
from .objects import base_map, hides
from .trials import clips_of, real_rows, usable_zones
from .zones import foot

ENOUGH = 20  # clean stretches per zone; roughly half survive the outline check
CLIPS_PER_CAMERA = 5
BUDGET = 3.6e9  # keeps room for the reserve cameras under the 20 GB cap


def scan(path, chosen) -> dict[str, list]:
    """Foot point of every clean stretch in each unused clip of the chosen cameras."""
    used = {c["clip"] for v in manifest.load()["cameras"].values() for c in v["clips"]}
    out = {}
    for clip, geom, types in read_archive(path, lambda c: manifest.wanted(c) and c not in used
                                          and camera_of(c) in chosen):
        camera = camera_of(clip)
        bases = base_map(clips_of(camera, "scored")[0])
        tracks = [{"boxes": t.boxes} for t in person_tracks(geom, types)[0]]

        def hidden(box, bases=bases):
            x1, y1, x2, y2 = (max(0, round(v)) for v in box)
            part = bases[y1:y2, x1:x2]
            return float(hides(part, box[3]).mean()) if part.size else 0.0

        out[clip] = [foot(s["stretch"][len(s["stretch"]) // 2])
                     for s in clean_stretches(tracks, cfg.frame_height(camera), hidden)]
    return out


def main(chosen: tuple[str, ...]) -> None:
    plan = manifest.load()
    listed = sum(c["size"] for v in plan["cameras"].values() for c in v["clips"])
    budget = min(BUDGET, cfg.DOWNLOAD_CAP - listed)
    archives = sorted(manifest.LABELS.glob("*.tar.gz"), key=lambda p: -p.stat().st_size)
    spare, source = defaultdict(dict), {}
    with ProcessPoolExecutor(8) as pool:
        for path, found in zip(archives, pool.map(functools.partial(scan, chosen=chosen), archives)):
            for clip, feet in found.items():
                spare[camera_of(clip)][clip], source[clip] = feet, str(path)
        videos = {k: v for day in pool.map(manifest.list_videos, cfg.DATES) for k, v in day.items()}
        options, wanted = {}, {}
        for camera, clips in spare.items():
            height, rows = Heights(camera), real_rows(camera)
            need = {z: np.median([height.at(*foot(r["box"])) for r in rows if r["zone"] == z])
                    for z in usable_zones(camera)}
            count = lambda feet: np.array([sum(height.at(*f) >= h for f in feet) for h in need.values()])
            have = count([foot(d["stretch"][len(d["stretch"]) // 2]) for d in donor_windows(camera)])
            wanted[camera] = [have, list(need)]
            options.update({c: count(feet) for c, feet in clips.items() if c in videos})
        before, spent, added, jobs = {k: v[0].copy() for k, v in wanted.items()}, 0, defaultdict(list), defaultdict(set)
        while True:
            def gain(clip):
                have = wanted[camera_of(clip)][0]
                return int((np.minimum(ENOUGH, have + options[clip]) - np.minimum(ENOUGH, have)).sum())

            fits = [c for c in options if len(added[camera_of(c)]) < CLIPS_PER_CAMERA
                    and spent + videos[c]["size"] <= budget]
            best = max(sorted(fits), key=gain, default=None)
            if best is None or gain(best) < 2:
                break
            camera = camera_of(best)
            wanted[camera][0] = wanted[camera][0] + options.pop(best)
            added[camera].append(best)
            spent += videos[best]["size"]
            jobs[source[best]].add(best)
        list(pool.map(manifest._save_tracks, jobs.items()))
    for camera, clips in added.items():
        plan["cameras"][camera]["clips"] += [
            {"clip": c, "role": "donor", "added": True, **videos[c]} for c in clips]
    cfg.MANIFEST.write_text(json.dumps(plan, indent=1) + "\n")
    for camera, (have, zones) in wanted.items():
        print(camera, len(added[camera]), "clips added |",
              ", ".join(f"{z} {a}->{b}" for z, a, b in zip(zones, before[camera], have)))
    print(f"{spent / 1e9:.2f} GB added")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or tuple(c for c in cfg.SPLIT if c not in ("G505", "G506")))
