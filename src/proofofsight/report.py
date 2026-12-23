"""Recomputes every reported number from the saved raw detections."""

import argparse
import json
from collections import defaultdict

import numpy as np

from . import config as cfg
from . import manifest, stats, trials
from .objects import hidden_share

RESULTS = cfg.ROOT / "results"
MOSTLY_HIDDEN = 0.5
SHARED_VIEWS = (("G299", "G330"), ("G336", "G341", "G436"))  # cameras that film the same area


def _scores(rows, threshold=cfg.IOU_HIT, name="detections") -> dict:
    """{(camera, zone): {unit: score}}, each unit averaged over its scored frames."""
    out = defaultdict(dict)
    hits = trials.with_hits(rows, threshold, name)
    for (camera, zone, unit), v in stats.unit_scores(
            hits, lambda r: (r["camera"], r["zone"], r["unit"])).items():
        out[camera, zone][unit] = v
    return out


def _donors(rows) -> dict:
    return {(r["camera"], r["zone"], r["unit"]): r["donor"] for r in rows}


def build_zones(real, synthetic, heights, keep=None) -> list[stats.Zone]:
    """Zones with 20+ real tracks and 5+ donors, the rule fixed in SPEC.md.

    `keep` limits the zones instead, for the extra analyses that drop some people.
    """
    r, s, donor, out = _scores(real), _scores(synthetic), _donors(synthetic), []
    for key in sorted(heights):
        units = sorted(s.get(key, {}))
        donors = np.array([donor[(*key, u)] for u in units])
        enough = len(r.get(key, {})) >= cfg.MIN_TRACKS and len(set(donors)) >= cfg.MIN_DONORS
        if (key in keep and key in r and units) if keep is not None else enough:
            out.append(stats.Zone(*key, heights[key], np.array(list(r[key].values())),
                                  np.array([s[key][u] for u in units]), donors))
    return out


def _simple(zones) -> float:
    return float(stats.spearman(np.array([z.synthetic.mean() for z in zones]),
                                np.array([z.real.mean() for z in zones])))


def _hidden_units(rows) -> set:
    """People whose full-body box is, on average over scored frames, more than half hidden."""
    shares = defaultdict(list)
    for r in rows:
        shares[r["camera"], r["zone"], r["unit"]].append(hidden_share(r["clip"], r["box"]))
    return {k for k, v in shares.items() if np.mean(v) > MOSTLY_HIDDEN}


def _hidden(real, synthetic, heights, keep) -> dict:
    kept, dropped = {}, {}
    for name, rows in (("real", real), ("synthetic", synthetic)):
        gone = _hidden_units(rows)
        everyone = {(r["camera"], r["zone"], r["unit"]) for r in rows}
        dropped[name] = {
            "/".join(z): round(sum(k[:2] == z for k in gone) / sum(k[:2] == z for k in everyone), 4)
            for z in sorted(keep)}
        kept[name] = [r for r in rows if (r["camera"], r["zone"], r["unit"]) not in gone]
    zones = build_zones(kept["real"], kept["synthetic"], heights, keep)
    return {"zones_left": len(zones), "pooled_without": _simple(zones), "share_dropped": dropped}


def _pairs(rows, kind: str) -> dict:
    """Hit rates with and without the edit, matched frame by frame."""
    hits = {(r["kind"], r["unit"], r["clip"], r["frame"]): r["hit"] for r in trials.with_hits(rows)}
    pairs = [(v, hits["unedited", *k[1:]]) for k, v in hits.items() if k[0] == kind]
    a, b = np.array(pairs, float).T
    return {"count": len(pairs), "edited_rate": float(a.mean()), "unedited_rate": float(b.mean()),
            "extra": float(a.mean() - b.mean()), "agreement": float((a == b).mean())}


def _secondary(real, synthetic, keep) -> dict:
    out = {}
    for name in ("blurred", "darkened"):
        drops = {}
        for kind, rows in (("real", real), ("synthetic", synthetic)):
            before, after = _scores(rows), _scores(rows, name=name)
            drops[kind] = [np.mean(list(before[k].values())) - np.mean(list(after[k].values()))
                           for k in sorted(keep)]
        out[name] = {
            "real_drop": float(np.mean(drops["real"])),
            "synthetic_drop": float(np.mean(drops["synthetic"])),
            "drop_correlation": float(stats.spearman(np.array(drops["real"]), np.array(drops["synthetic"]))),
            "per_zone": {"/".join(k): [round(float(a), 4), round(float(b), 4)]
                         for k, a, b in zip(sorted(keep), drops["real"], drops["synthetic"])}}
    return out


def _reencoded(rows, real, keep) -> dict:
    """The same people and frames, original footage against the re-encoded copy."""
    original = {(r["unit"], r["frame"]): r["hit"] for r in trials.with_hits(real)}
    rows = [r for r in trials.with_hits(rows) if (r["camera"], r["zone"]) in keep]
    copy = np.array([r["hit"] for r in rows], float)
    first = np.array([original[r["unit"], r["frame"]] for r in rows], float)
    return {"people": len(rows), "original_recall": float(first.mean()),
            "reencoded_recall": float(copy.mean()), "agreement": float((copy == first).mean())}


def compute(split: str, resamples: int = stats.RESAMPLES) -> dict:
    raw = {n: trials.load(split, n) for n in ("real", "reencoded", "synthetic", "placebo", "identity")}
    cameras = {c: v for c, v in manifest.load()["cameras"].items() if v["split"] == split}
    heights = {(c, z): v["median_height"] for c, info in cameras.items()
               for z, v in info["zones"].items() if v["usable"]}
    real, synthetic = raw["real"], raw["synthetic"]
    zones = build_zones(real, synthetic, heights)
    keep = {(z.camera, z.zone) for z in zones}
    main = stats.correlations(zones, resamples)
    placebo = _pairs(raw["placebo"], "placebo")
    identity = _pairs(raw["identity"], "identity")
    word, rules = stats.verdict(main, placebo["extra"], identity["agreement"])
    loose = _scores(real, 0.3)
    apart = {}
    for group in SHARED_VIEWS:
        left = [z for z in zones if z.camera not in group]
        if 1 < len(left) < len(zones):
            apart[" ".join(group)] = _simple(left)
    donors = defaultdict(set)
    for r in synthetic:
        donors[r["camera"]].add(r["donor"])
    return {
        "split": split,
        "verdict": word,
        "rules": {k: bool(v) for k, v in rules.items()},
        "main": main,
        "placebo": placebo,
        "identity": identity,
        "zones": [{"camera": z.camera, "zone": z.zone, "height": z.height, "tracks": len(z.real),
                   "real_recall": float(z.real.mean()), "synthetic_recall": float(z.synthetic.mean()),
                   "placements": len(z.synthetic), "donors": len(set(z.donors))} for z in zones],
        "zones_without_enough_donors": sorted("/".join(k) for k in heights if k not in keep),
        "donors_per_camera": {c: len(d) for c, d in sorted(donors.items())},
        "zone_variation_p": stats.zone_variation_p([z.real for z in zones]),
        "ceiling": stats.ceiling([z.real for z in zones]),
        "without_shared_views": apart,
        "real_recall_iou_0.3": float(np.mean([np.mean(list(loose[k].values())) for k in keep])),
        "real_recall_iou_0.5": float(np.mean([z.real.mean() for z in zones])),
        "reencoded": _reencoded(raw["reencoded"], real, keep),
        "mostly_hidden": _hidden(real, synthetic, heights, keep),
        "secondary": _secondary(real, synthetic, keep),
    }


def rounded(value, digits: int = 6):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


def path_of(split: str):
    return RESULTS / f"{split}.json"


def write(split: str) -> dict:
    RESULTS.mkdir(exist_ok=True)
    numbers = rounded(compute(split))
    path_of(split).write_text(json.dumps(numbers, indent=1) + "\n")
    return numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "held_out"))
    n = write(parser.parse_args().split)
    m = n["main"]
    print(n["verdict"], n["rules"])
    print({k: m[k] for k in m if k != "leave_one_out"})
    print({k: n[k] for k in ("placebo", "identity", "zones_without_enough_donors", "donors_per_camera")})


if __name__ == "__main__":
    main()
