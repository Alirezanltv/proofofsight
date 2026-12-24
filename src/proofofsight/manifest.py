"""Chooses clips from labels alone and records each one's role. Never looks at detections."""

import json
import os
import tarfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from . import config as cfg
from .labels import camera_of, person_tracks, read_archive
from .zones import assign

LABELS = cfg.DATA / "labels"
TRACKS = cfg.DATA / "tracks"


def in_viewpoint(clip: str) -> bool:
    days = cfg.VIEWPOINT_DAYS.get(camera_of(clip))
    return days is None or int(clip[8:10]) in days


def wanted(clip: str) -> bool:
    return camera_of(clip) in cfg.SPLIT and in_viewpoint(clip)


def fetch_labels() -> None:
    LABELS.mkdir(parents=True, exist_ok=True)

    def fetch(job):
        name, day = job
        path = LABELS / f"{name}_{day}.tar.gz"
        if not path.exists():
            part = path.with_suffix(".part")
            with urllib.request.urlopen(f"{cfg.LABEL_API}{name}/{day}", timeout=60) as r:
                part.write_bytes(r.read())
            os.replace(part, path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [(s, d) for s in cfg.LABEL_SETS for d in cfg.DATES]))


def list_videos(day: str) -> dict[str, dict]:
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    out, token = {}, None
    while True:
        query = {"list-type": "2", "prefix": f"{cfg.PREFIX}{day}/"}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(
            f"{cfg.BUCKET}?{urllib.parse.urlencode(query)}", timeout=30
        ) as r:
            tree = ET.fromstring(r.read())
        for item in tree.iter(ns + "Contents"):
            key = item.findtext(ns + "Key")
            if key.endswith(".r13.avi"):
                out[key.rsplit("/", 1)[-1].removesuffix(".r13.avi")] = {
                    "key": key,
                    "size": int(item.findtext(ns + "Size")),
                    "etag": item.findtext(ns + "ETag").strip('"'),
                }
        token = tree.findtext(ns + "NextContinuationToken")
        if not token:
            return out


def summarise(path) -> tuple[dict, Counter]:
    """Per clip: (zone, median labelled height) of each track that could be scored."""
    clips, totals = {}, Counter()
    for clip, geom, types in read_archive(path, wanted):
        tracks, counts = person_tracks(geom, types)
        totals.update(counts)
        rows = []
        for track in tracks:
            zone, keys = assign(track.boxes, track.keyframes, cfg.frame_height(camera_of(clip)))
            if keys:
                heights = [track.boxes[t][3] - track.boxes[t][1] for t in keys]
                rows.append((zone, float(np.median(heights))))
        clips[clip] = rows
    return clips, totals


def _greedy(clips: list[str], n: int, gain) -> list[str]:
    chosen: list[str] = []
    for _ in range(n):
        chosen.append(max((c for c in clips if c not in chosen), key=lambda c: gain([*chosen, c])))
    return chosen


def choose(clips: dict[str, list], n_scored: int):
    """Scored clips that fill the most zones, then donor clips covering those zones' heights."""

    def zone_counts(names):
        return Counter(zone for c in names for zone, _ in clips[c])

    names = sorted(clips)
    scored = _greedy(
        names, n_scored, lambda s: sum(min(cfg.MIN_TRACKS, v) for v in zone_counts(s).values())
    )
    counts = zone_counts(scored)
    zones = sorted(z for z, v in counts.items() if v >= cfg.MIN_TRACKS)
    heights = {z: float(np.median([h for c in scored for y, h in clips[c] if y == z])) for z in zones}

    def donors(names):
        return {z: sum(h >= heights[z] for c in names for _, h in clips[c]) for z in zones}

    donor = _greedy(
        [c for c in names if c not in scored],
        cfg.DONOR_CLIPS,
        # First give every zone 10 donors; then prefer the clips with the most of them.
        lambda s: (sum(min(10, v) for v in donors(s).values()), sum(donors(s).values())),
    )
    tall_enough = donors(donor)
    table = {
        f"{z[0]},{z[1]}": {
            "tracks": counts[z],
            "median_height": heights[z],
            "donors_tall_enough": tall_enough[z],
            "usable": tall_enough[z] >= cfg.MIN_DONORS,
        }
        for z in zones
    }
    return scored, donor, table


def _save_tracks(job) -> None:
    path, names = job
    for clip, geom, types in read_archive(path, lambda c: c in names):
        tracks, _ = person_tracks(geom, types)
        rows = [
            {
                "ids": t.ids,
                "keyframes": sorted(t.keyframes),
                "boxes": [[f, *t.boxes[f]] for f in sorted(t.boxes)],
            }
            for t in tracks
        ]
        (TRACKS / f"{clip}.json").write_text(json.dumps(rows))


def load_tracks(clip: str) -> list[dict]:
    rows = json.loads((TRACKS / f"{clip}.json").read_text())
    for row in rows:
        row["boxes"] = {b[0]: tuple(b[1:]) for b in row["boxes"]}
    return rows


def load() -> dict:
    return json.loads(cfg.MANIFEST.read_text())


def _archives() -> list:
    """Largest first. A clip that is in several archives is read from the last of them."""
    return sorted(LABELS.glob("*.tar.gz"), key=lambda p: -p.stat().st_size)


def _names_in(path) -> set[str]:
    with tarfile.open(path, mode="r|gz") as archive:
        return {m.name.rsplit("/", 1)[-1].removesuffix(".geom.yml") for m in archive if m.name.endswith(".geom.yml")}


def save_listed_tracks() -> int:
    """Writes the label tracks of the clips in manifest.json that lack them. Never changes manifest.json."""
    listed = {c["clip"] for v in load()["cameras"].values() for c in v["clips"]}
    missing = {c for c in listed if not (TRACKS / f"{c}.json").exists()}
    if not missing:
        return 0
    fetch_labels()
    TRACKS.mkdir(parents=True, exist_ok=True)
    archives, source, jobs = _archives(), {}, defaultdict(set)
    with ProcessPoolExecutor(8) as pool:
        for path, names in zip(archives, pool.map(_names_in, archives)):
            source.update(dict.fromkeys(names & missing, str(path)))
        if lost := missing - source.keys():
            raise SystemExit(f"no labels found for {sorted(lost)}")
        for clip in missing:
            jobs[source[clip]].add(clip)
        list(pool.map(_save_tracks, jobs.items()))
    return len(missing)


def build() -> dict:
    fetch_labels()
    TRACKS.mkdir(parents=True, exist_ok=True)
    archives = _archives()
    clips: dict[str, list] = {}
    source: dict[str, str] = {}
    totals: Counter = Counter()
    with ProcessPoolExecutor(8) as pool:
        for path, (found, counts) in zip(archives, pool.map(summarise, archives)):
            clips.update(found)
            source.update(dict.fromkeys(found, str(path)))
            totals += counts
        videos = {k: v for day in pool.map(list_videos, cfg.DATES) for k, v in day.items()}
        by_camera = defaultdict(dict)
        for clip, rows in clips.items():
            by_camera[camera_of(clip)][clip] = rows
        manifest = {"label_commit": cfg.LABEL_COMMIT, "track_totals": dict(totals), "cameras": {}}
        jobs = defaultdict(set)
        for camera, split in cfg.SPLIT.items():
            scored, donor, table = choose(by_camera[camera], cfg.SCORED_CLIPS[split])
            rows = [(c, "scored") for c in scored] + [(c, "donor") for c in donor]
            for c, _ in rows:
                jobs[source[c]].add(c)
            manifest["cameras"][camera] = {
                "split": split,
                "zones": table,
                "clips": [{"clip": c, "role": role, **videos[c]} for c, role in rows],
            }
        list(pool.map(_save_tracks, jobs.items()))
    cfg.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    if cfg.MANIFEST.exists():  # the clips are chosen and published, so only their labels are fetched
        print(f"manifest.json kept as it is; wrote the labels of {save_listed_tracks()} clips to {TRACKS}")
        return
    manifest = build()
    print("tracks in the chosen cameras:", manifest["track_totals"])
    totals: Counter = Counter()
    for camera, info in manifest["cameras"].items():
        usable = sum(z["usable"] for z in info["zones"].values())
        size = sum(c["size"] for c in info["clips"]) / 1e9
        totals[info["split"], "zones"] += usable
        totals[info["split"], "GB"] += size
        tracks = sorted((z["tracks"] for z in info["zones"].values()), reverse=True)
        print(f"{info['split']:12} {camera} zones {usable:2} {size:.2f} GB tracks {tracks}")
    print({" ".join(k): round(v, 2) for k, v in totals.items()})


if __name__ == "__main__":
    main()
