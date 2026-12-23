"""Compares every planned pasted height with real labelled people whose feet were close by.

Labels only, no detector and no use of the size rule, except where too few people stood nearby.
Usage: python -m proofofsight.audit development held_out
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from .composite import DONORS, MIDDLE, Heights, moved_path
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


def check(heights: Heights, x: float, y: float, pasted: float) -> dict:
    line = heights.at(x, y)
    real, count = nearby_height(heights.points, x, y, line)
    return {"pasted": round(pasted), "real": round(real or line), "nearby_people": count,
            "from": "nearby people" if real else "fitted line", "ratio": round(pasted / (real or line), 3)}


def outside(ratio: float) -> bool:
    return not RANGE[0] <= ratio <= RANGE[1]


def audit_camera(camera: str) -> list[dict]:
    heights = Heights(camera)
    donors = {d["file"]: d for d in json.loads((DONORS / camera / "donors.json").read_text())}
    plan = json.loads((PLANS / f"{cfg.SPLIT[camera]}.json").read_text())["synthetic"]
    rows = []
    for p in (p for p in plan if p["camera"] == camera):
        box = moved_path(donors[p["file"]], p["x"], p["y"], p["scale"])[MIDDLE]
        x, y = foot(box)
        rows.append({"unit": p["unit"], "donor": p["donor"], "x": round(x), "y": round(y)}
                    | check(heights, x, y, box[3] - box[1]))
    return rows


def main(splits: list[str]) -> None:
    names = [c for s in splits for c in cameras(s)]
    with ProcessPoolExecutor(6) as pool:
        found = dict(zip(names, pool.map(audit_camera, names)))
    known = json.loads(FILE.read_text()) if FILE.exists() else {}
    known["after"] = known.get("after", {}) | {
        c: {"placements": len(rows), "outside": [r for r in rows if outside(r["ratio"])],
            "by_fitted_line": sum(r["from"] == "fitted line" for r in rows)} for c, rows in found.items()}
    FILE.write_text(json.dumps(known, indent=1) + "\n")
    for camera, rows in found.items():
        print(camera, f"{sum(outside(r['ratio']) for r in rows)} of {len(rows)} outside")


if __name__ == "__main__":
    main(sys.argv[1:] or ["development", "held_out"])
