"""Compares every planned pasted height with real standing people whose feet were close by.

Labels only, no detector. Each placement is checked in its three scored frames. Where fewer than
five standing people were near, there is nothing independent to compare with, and it says so.
Usage: python -m proofofsight.audit development held_out
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from .composite import DONORS, SCORE_AT, Heights, moved_path
from .run import PLANS, cameras
from .zones import foot

FILE = cfg.ROOT / "audit_sizes.json"
RANGE = (0.8, 1.25)
SIDEWAYS = 160  # half a zone; on a tilted camera, people further to the side stand at another depth
ROWS = (0.05, 0.1, 0.15)  # shares of the person's height, widened until ENOUGH tracks are found
ENOUGH = 5


def nearby_height(points: np.ndarray, x: float, y: float, expected: float) -> tuple[float | None, int]:
    """Median height of real people with feet near (x, y), and how many there were."""
    beside = np.abs(points[:, 0] - x) <= SIDEWAYS
    for share in ROWS:
        near = beside & (np.abs(points[:, 1] - y) <= share * expected)
        if near.sum() >= ENOUGH:
            return float(np.median(points[near, 2])), int(near.sum())
    return None, int(near.sum())


def outside(ratio: float) -> bool:
    return not RANGE[0] <= ratio <= RANGE[1]


def check(heights: Heights, boxes: list) -> dict | None:
    """The frame farthest from real people's height, or None if nobody stood near in any frame."""
    found = []
    for box in boxes:
        real, count = nearby_height(heights.points, *foot(box), heights.at(*foot(box)))
        if real:
            tall = box[3] - box[1]
            found.append({"pasted": round(tall), "real": round(real), "nearby_people": count,
                          "ratio": round(tall / real, 3)})
    return max(found, key=lambda f: abs(np.log(f["ratio"]))) if found else None


def audit_camera(camera: str, plan: list[dict] | None = None, donors: dict | None = None) -> dict:
    heights = Heights(camera)
    if plan is None:
        plan = json.loads((PLANS / f"{cfg.SPLIT[camera]}.json").read_text())["synthetic"]
        listed = json.loads((DONORS / camera / "donors.json").read_text())
        donors = {d["donor"]: d for d in listed}
    out = {"placements": 0, "not_checkable": 0, "outside": []}
    for p in (p for p in plan if p["camera"] == camera):
        path = moved_path(donors[p["donor"]], p["x"], p["y"], p["scale"])
        found = check(heights, [path[i] for i in SCORE_AT])
        out["placements"] += 1
        out["not_checkable"] += found is None
        if found and outside(found["ratio"]):
            out["outside"].append({"unit": p["unit"], "donor": p["donor"],
                                   "x": round(p["x"]), "y": round(p["y"])} | found)
    return out


def main(splits: list[str]) -> None:
    names = [c for s in splits for c in cameras(s)]
    with ProcessPoolExecutor(6) as pool:
        found = dict(zip(names, pool.map(audit_camera, names)))
    known = json.loads(FILE.read_text()) if FILE.exists() else {}
    known["after"] = known.get("after", {}) | found
    FILE.write_text(json.dumps(known, indent=1) + "\n")
    for camera, f in found.items():
        print(f"{camera}: {len(f['outside'])} of {f['placements']} outside, "
              f"{f['not_checkable']} with too few people near")


if __name__ == "__main__":
    main(sys.argv[1:] or ["development", "held_out"])
