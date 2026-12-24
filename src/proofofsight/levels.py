"""Chooses the stronger blur and darkening of the secondary test. Development cameras, real people only.

The rule was fixed before any level was tried: of the round-number levels below, take the one whose
average drop in real recall over the usable zones is closest to 17.5 points, the middle of the
requested 15 to 20. One level, brightness x 0.06, was added after the first sweep, because its two
neighbours fell on either side of the requested range (14 and 24 points). Never part of the verdict.
Usage: python -m proofofsight.levels
"""

import functools
import json

import numpy as np

from . import config as cfg
from . import run, trials
from .controls import blurred, darkened
from .report import RESULTS, _scores

FILE = RESULTS / "levels.json"
GOAL = 0.175
BLURS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0)  # Gaussian sigma in pixels
DARKENINGS = (0.2, 0.15, 0.1, 0.07, 0.06, 0.05, 0.03)  # brightness is multiplied by this


def closest(drops: dict[float, float]) -> float:
    return min(drops, key=lambda level: abs(drops[level] - GOAL))


def main() -> None:
    from .detect import Detector

    changes = {"detections": None}
    changes |= {f"blur {s}": functools.partial(blurred, sigma=s) for s in BLURS}
    changes |= {f"dark {a}": functools.partial(darkened, share=a) for a in DARKENINGS}
    zones = {tuple(z.split("/")) for z in run.settled("development")}
    rows = [r for c in cfg.DEVELOPMENT for r in trials.real_rows(c) if (c, r["zone"]) in zones]
    rows = trials.detect_original(rows, Detector(), changes)
    trials.save(rows, "development", "levels")
    recall = {name: float(np.mean([np.mean(list(units.values())) for units in _scores(rows, name=name).values()]))
              for name in changes}
    drops = {kind: {level: round(recall["detections"] - recall[f"{kind} {level}"], 4) for level in levels}
             for kind, levels in (("blur", BLURS), ("dark", DARKENINGS))}
    out = {"zones": len(zones), "real_recall": round(recall["detections"], 4), "goal": GOAL,
           "real_recall_drop": drops, "chosen": {k: closest(v) for k, v in drops.items()}}
    FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
