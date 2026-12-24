"""Recomputes every reported number from the saved raw detections."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import config as cfg
from . import manifest, stats, trials
from .composite import _covered
from .controls import SECONDARY
from .labels import camera_of
from .objects import hidden_share

RESULTS = cfg.ROOT / "results"
MOSTLY_HIDDEN = 0.5
FALSE_REASSURANCE = (0.6, 0.3)  # pasted recall at least, real recall at most
UPRIGHT = 1.8  # box height over width
SHARED_VIEWS = (("G299", "G330"), ("G336", "G341", "G436"), ("G505", "G506"))  # cameras that film the same area


# For the stricter check: cameras that can see the same people at the same time, even from afar or
# through a glass door. Any other camera is a place of its own.
PLACES = {"gym": ("G299", "G330"), "bus station": ("G336", "G341", "G436", "G505", "G506", "G331"),
          "school entrance": ("G421", "G638")}
SAME_PERSON = cfg.ROOT / "same_person.json"  # donors judged by eye to be one person; in doubt, the same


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
        shares[r["camera"], r["zone"], r["unit"]].append(hidden_share(r["clip"], r["box"], r.get("foot_row")))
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
    people = len({k[1] for k in hits if k[0] == kind})
    return {"count": len(pairs), "units": people, "edited_rate": float(a.mean()), "unedited_rate": float(b.mean()),
            "extra": float(a.mean() - b.mean()), "agreement": float((a == b).mean())}


def _secondary(real, synthetic, keep) -> dict:
    out = {}
    for name in SECONDARY:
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


def _reassurance(zones) -> dict:
    """How much higher pasted recall is, and the zones where it would hide a real problem."""
    pasted, real = (np.array([getattr(z, n).mean() for z in zones]) for n in ("synthetic", "real"))
    high, low = FALSE_REASSURANCE
    found = [z for z, p, r in zip(zones, pasted, real) if p >= high - 1e-9 and r <= low + 1e-9]
    return {"average_gap": float((pasted - real).mean()),
            "false_reassurance": ["/".join((z.camera, z.zone)) for z in found]}


def _simple_case(row, tracks) -> bool:
    """Is this person, real or pasted, alone, unhidden and upright in this frame?"""
    x1, y1, x2, y2 = row["box"]
    if y2 - y1 < UPRIGHT * (x2 - x1) or hidden_share(row["clip"], row["box"], row.get("foot_row")) > 0.05:
        return False
    others = (t["boxes"].get(row["frame"]) for n, t in enumerate(tracks) if f"{row['clip']}#{n}" != row["unit"])
    return not any(o and _covered(row["box"], o) > 0.1 for o in others)


def _gap_check(real, synthetic, keep) -> dict:
    """How much of the gap is left when both sides count only people alone, unhidden and upright."""
    tracks = {c: manifest.load_tracks(c) for c in {r["clip"] for r in real + synthetic}}
    out, scores = {}, {}
    for name, rows in (("real", real), ("pasted", synthetic)):
        rows = sorted(rows, key=lambda r: r["clip"])
        scores[name] = _scores(rows)
        scores[f"{name}_simple"] = _scores([r for r in rows if _simple_case(r, tracks[r["clip"]])])
    zones = [k for k in sorted(keep) if all(len(s.get(k, {})) >= 5 for s in scores.values())]
    for name, s in scores.items():
        out[name] = float(np.mean([np.mean(list(s[k].values())) for k in zones])) if zones else 0.0
    return out | {"zones": len(zones)}


def place_of(camera: str) -> str:
    return next((p for p, cameras in PLACES.items() if camera in cameras), camera)


def moments(clips) -> dict[str, str]:
    """{clip: name of its time slot}. Clips of one place that overlap in time at all are one slot."""
    out, last = {}, {}
    for clip in sorted(clips, key=lambda c: c.split(".")[:3]):
        day, begin, end = clip.split(".")[:3]
        place = place_of(camera_of(clip))
        name, until = last.get((place, day), (None, ""))
        if name is None or begin >= until:
            name, until = clip, ""
        last[place, day] = (name, max(until, end))
        out[clip] = name
    return out


def with_moments(zones, real) -> list[stats.Zone]:
    """Adds to each zone what the stricter check needs: place, time slots and people."""
    keep, units = {(z.camera, z.zone) for z in zones}, defaultdict(dict)
    for r in real:
        if (r["camera"], r["zone"]) in keep:
            units[r["camera"], r["zone"]].setdefault(r["unit"], r["clip"])  # the order build_zones uses
    slot = moments({c for u in units.values() for c in u.values()})
    same = {d: f"person {k}" for k, p in enumerate(json.loads(SAME_PERSON.read_text())) for d in p["donors"]}
    return [replace(z, place=place_of(z.camera),
                    moments=np.array([slot[c] for c in units[z.camera, z.zone].values()]),
                    people=np.array([same.get(d, d) for d in z.donors])) for z in zones]


def _shared(zones, main, placebo, identity, resamples: int) -> dict:
    """The verdict if nobody could count as independent evidence twice. Never replaces the verdict."""
    draws = stats.shared_bootstrap(zones, resamples)
    strict = {f"{k}_ci": stats.interval(v) for k, v in draws.items()}
    word, rules = stats.verdict(main | strict, placebo["extra"], identity["agreement"])
    seen = defaultdict(set)
    for z in zones:
        for m in z.moments:
            seen[m].add(z.camera)
    return strict | {
        "verdict": word, "rules": {k: bool(v) for k, v in rules.items()},
        "fragile": word != stats.verdict(main, placebo["extra"], identity["agreement"])[0],
        "time_slots": len(seen), "tracks": sum(len(z.real) for z in zones),
        "tracks_in_shared_slots": sum(len(seen[m]) > 1 for z in zones for m in z.moments),
        "donors": len({d for z in zones for d in z.donors}),
        "different_people": len({(z.place, p) for z in zones for p in z.people}),
        "zones_with_fewer_than_5_people": ["/".join((z.camera, z.zone)) for z in zones
                                           if len(set(z.people)) < cfg.MIN_DONORS]}


def fragile_reason(n: dict) -> str:
    """Empty if the verdict holds under the stricter check. Otherwise what changes, and why."""
    s, m, why = n["shared_moments"], n["main"], []
    if not s["fragile"]:
        return ""
    span = lambda pair: f"{pair[0]:.2f} to {pair[1]:.2f}"
    parts = (("pooled correlation", "pooled_ci"), ("correlation inside cameras", "within_ci"),
             ("advantage over height", "advantage_ci"))
    for (rule, before), (name, key) in zip(list(n["rules"].items())[:3], parts):
        if before != s["rules"][rule]:
            why.append(f"the interval of the {name} moves from {span(m[key])} to {span(s[key])}, "
                       f"so rule {rule[0]} {'now holds' if s['rules'][rule] else 'no longer holds'}")
    if "FAIL" in (n["verdict"], s["verdict"]):
        why.append(f"the upper end of the pooled interval moves from {m['pooled_ci'][1]:.2f} to "
                   f"{s['pooled_ci'][1]:.2f}, and FAIL needs it below 0.6")
    return (f"The verdict {n['verdict']} becomes {s['verdict']} when people who may have been filmed more than "
            f"once in the same place and time slot no longer count as separate evidence: {'; '.join(why)}.")


def headline(n: dict) -> str:
    """The verdict for any summary. It says so when the result is fragile, and why."""
    why = fragile_reason(n)
    return f"{n['verdict']}, but FRAGILE. {why}" if why else n["verdict"]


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
    shared = _shared(with_moments(zones, real), main, placebo, identity, resamples)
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
        "shared_moments": shared,
        "placebo": placebo,
        "identity": identity,
        "zones": [{"camera": z.camera, "zone": z.zone, "height": z.height, "tracks": len(z.real),
                   "real_recall": float(z.real.mean()), "synthetic_recall": float(z.synthetic.mean()),
                   "placements": len(z.synthetic), "donors": len(set(z.donors))} for z in zones],
        "reassurance": _reassurance(zones),
        "gap_check": _gap_check(real, synthetic, keep),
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
    print(headline(n), n["rules"])
    print({"stricter check": n["shared_moments"]})
    print({k: m[k] for k in m if k != "leave_one_out"})
    print({k: n[k] for k in ("placebo", "identity", "zones_without_enough_donors", "donors_per_camera")})


if __name__ == "__main__":
    main()
