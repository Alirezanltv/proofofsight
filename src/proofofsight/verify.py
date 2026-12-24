"""Checks the published numbers against the raw detections. Exits non-zero if anything is off.

Any of the four verdicts is fine. What fails: a number that differs, a donor clip that was also
scored, a held-out camera used in development, or a preregistration changed after scoring.
"""

import hashlib
import json
import sys

from . import config as cfg
from . import detect, manifest, page, report, trials
from .labels import camera_of

SPLITS = ("development", "held_out")


def scored_splits() -> list[str]:
    return [s for s in SPLITS if report.path_of(s).exists() or (trials.RAW / s).exists()
            and any((trials.RAW / s).iterdir())]


def differing(old, new, where: str = "") -> list[str]:
    """Paths at which two nested results differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [p for k in sorted({*old, *new}, key=str)
                for p in differing(old.get(k), new.get(k), f"{where}/{k}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for i, (a, b) in enumerate(zip(old, new)) for p in differing(a, b, f"{where}/{i}")]
    if isinstance(old, float) and isinstance(new, float) and abs(old - new) <= 2e-6:
        return []
    return [] if old == new else [f"{where}: published {old}, recomputed {new}"]


def check_numbers(split: str) -> list[str]:
    path = report.path_of(split)
    if not path.exists():
        return []  # scored but not yet reported
    if not (trials.RAW / split).exists():
        return [f"{split}: raw detections are missing, so the numbers cannot be checked"]
    problems = differing(json.loads(path.read_text()), report.rounded(report.compute(split)), split)
    if split == "held_out" and (not page.REPORT.exists() or page.REPORT.read_text() != page.expected()):
        problems.append("REPORT.md does not say what the numbers say")
    if split == "held_out" and (not page.EXPLORATORY.exists()
                                or page.EXPLORATORY.read_text() != page.expected_exploratory()):
        problems.append("EXPLORATORY.md does not say what the numbers say")
    return problems


def check_donors() -> list[str]:
    problems, scored = [], set()
    for camera, info in manifest.load()["cameras"].items():
        roles: dict = {}
        for c in info["clips"]:
            roles.setdefault(c["clip"], set()).add(c["role"])
        problems += [f"{c} is both scored and donor" for c, r in roles.items() if len(r) > 1]
        scored |= {c["clip"] for c in info["clips"] if c["role"] == "scored"}
    for split in SPLITS:
        for path in sorted((trials.RAW / split).glob("*.jsonl")):
            rows = trials.load(split, path.stem)
            used = {r["clip"] for r in rows}
            donors = {r["donor"].split("#")[0] for r in rows if "donor" in r}
            problems += [f"{split}/{path.stem}: donor clip {c} was scored" for c in sorted(donors & (used | scored))]
            problems += [f"{split}/{path.stem}: {c} is not a scored clip" for c in sorted(used - scored)]
    return problems


def check_split() -> list[str]:
    problems = [f"{c} changed split" for c, v in manifest.load()["cameras"].items() if cfg.SPLIT[c] != v["split"]]
    for split in SPLITS:
        for path in sorted((trials.RAW / split).glob("*.jsonl")):
            for camera in sorted({camera_of(r["clip"]) for r in trials.load(split, path.stem)}):
                home = cfg.SPLIT.get(camera)
                if (home == "development") != (split == "development"):
                    problems.append(f"{camera} ({home}) was used in {split}/{path.stem}")
    return problems


def check_preregistration() -> list[str]:
    folder = trials.RAW / "held_out"
    if not detect.LEDGER.exists():
        return ["held-out results exist without a logged run"] if folder.exists() and any(folder.iterdir()) else []
    ledger = json.loads(detect.LEDGER.read_text())
    if not detect.PREREGISTRATION.exists():
        return ["PREREGISTRATION.md is missing"]
    now = hashlib.sha256(detect.PREREGISTRATION.read_bytes()).hexdigest()
    return [] if now == ledger["preregistration_sha256"] else ["PREREGISTRATION.md changed after scoring"]


def main() -> int:
    problems = check_donors() + check_split() + check_preregistration()
    if not problems:
        for split in scored_splits():
            problems += check_numbers(split)
    for p in problems[:40]:
        print("PROBLEM:", p)
    if problems:
        return 1
    for split in scored_splits():
        if report.path_of(split).exists():
            print(f"{split}: every number matches; verdict {report.headline(json.loads(report.path_of(split).read_text()))}")
    print("verify: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
