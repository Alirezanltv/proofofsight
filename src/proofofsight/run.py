"""Runs the experiment's stages. Held-out cameras need an approved, committed preregistration.

Stages: donors (cut people out), plan (choose places), then the scored stages.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import composite, controls, manifest, objects, report, trials
from . import config as cfg
from .detect import check_writable
from .footage import BACKGROUND

PLANS = cfg.WORK / "plans"
FROZEN = cfg.ROOT / "frozen.json"
SCORED = ("real", "reencoded", "synthetic", "placebo", "identity")


def cameras(split: str) -> tuple[str, ...]:
    return {"development": cfg.DEVELOPMENT, "held_out": cfg.HELD_OUT}[split]


def cut_people(names) -> None:
    """Donors and identity cutouts. Uses labels and the segmenter, never the detector."""
    from .segment import Segmenter

    tool = Segmenter()
    for camera in names:
        composite.prepare_donors(camera, tool)
        controls.cut_identity(camera, tool)


def make_plan(split: str) -> None:
    from concurrent.futures import ProcessPoolExecutor

    check_writable(PLANS, split)
    PLANS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        placed = list(pool.map(composite.plan, cameras(split)))
        placebo = [p for part in pool.map(controls.plan_placebo, cameras(split)) for p in part]
    (PLANS / f"{split}.json").write_text(json.dumps({
        "synthetic": [p for part, _ in placed for p in part],
        "notes": {c: notes for c, (_, notes) in zip(cameras(split), placed)},
        "placebo": placebo,
        "reencoded": [r for c in cameras(split) for r in controls.plan_reencoded(c)],
    }))
    for camera, (_, notes) in zip(cameras(split), placed):
        print(camera, notes)
    print(len(settled(split)), "zones have enough donors")
    print(len(placebo), "placebo patches")


def settled(split: str) -> list[str]:
    """Zones that keep pasted people from enough donors. Known before any scoring."""
    notes = json.loads((PLANS / f"{split}.json").read_text())["notes"]
    return [f"{c}/{z}" for c, zones in notes.items() for z, n in zones.items()
            if n["donors"] >= cfg.MIN_DONORS]


def check_inputs(split: str) -> str:
    """Confirms that the plan and the cutouts belong together, and returns their hash."""
    plan = PLANS / f"{split}.json"
    rejected, total = set(json.loads(composite.REJECTED.read_text())), hashlib.sha256()
    donors = {(c, d["file"]): d["donor"] for c in cameras(split)
              for d in json.loads((composite.DONORS / c / "donors.json").read_text())}
    for p in json.loads(plan.read_text())["synthetic"]:
        if donors.get((p["camera"], p["file"])) != p["donor"] or p["donor"] in rejected:
            raise SystemExit(f"{p['unit']}: the plan does not match the cutouts; plan again")
    folders = [f for c in cameras(split) for f in (composite.DONORS / c, cfg.WORK / "identity" / c)]
    for path in [plan, *sorted(p for f in folders for p in f.iterdir())]:
        total.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def _sha(paths) -> str:
    """One hash over the names and contents of some files."""
    total = hashlib.sha256()
    for path in sorted(paths):
        total.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def prepared() -> dict:
    """Everything the held-out run depends on besides the code, by hash."""
    names, zones = cameras("held_out"), sorted(settled("held_out"))
    clips = [k for c in names for role in ("scored", "donor") for k in trials.clips_of(c, role)]
    lists = [composite.DONORS / c / "donors.json" for c in names]
    donors = [f"{c} {d['donor']}" for c, path in zip(names, lists) for d in json.loads(path.read_text())]
    return {
        "zones": zones,
        "donors_per_camera": {c: sum(d.startswith(c) for d in donors) for c in names},
        "sha256": {
            "zones": hashlib.sha256("\n".join(zones).encode()).hexdigest(),
            "donor list": hashlib.sha256("\n".join(donors).encode()).hexdigest(),
            "donor cutouts": _sha(p for c in names for p in (composite.DONORS / c).iterdir()),
            "rejected donors": _sha([composite.REJECTED]),
            "same-person list": _sha([report.SAME_PERSON]),
            "fixed-object masks": _sha([objects.FILE]),
            "background images": _sha(BACKGROUND / f"{k}.png" for k in clips),
            "label tracks": _sha(manifest.TRACKS / f"{k}.json" for k in clips),
            "clips and roles": _sha([cfg.MANIFEST]),
            "placements and placebo patches": _sha([PLANS / "held_out.json"]),
            "identity people": _sha(p for c in names for p in (cfg.WORK / "identity" / c).iterdir()),
        },
    }


def check_frozen() -> None:
    """Stops unless the preparation is exactly what the preregistration records."""
    from .detect import PREREGISTRATION, _git

    if not _git("ls-files", FROZEN.name).strip():
        raise SystemExit("frozen.json is not committed")
    frozen, now = json.loads(FROZEN.read_text()), prepared()
    changed = [k for k, v in now["sha256"].items() if frozen["sha256"].get(k) != v]
    if changed or frozen != now:
        raise SystemExit(f"changed since the freeze: {', '.join(changed) or 'zones or donors'}")
    text = PREREGISTRATION.read_text() if PREREGISTRATION.exists() else ""
    absent = [k for k, v in now["sha256"].items() if v not in text]
    if absent:
        raise SystemExit(f"PREREGISTRATION.md does not record the frozen {', '.join(absent)}")


def score(split: str, stage: str, detector) -> None:
    if stage == "real":
        rows = [r for camera in cameras(split) for r in trials.real_rows(camera)]
        rows = trials.detect_original(rows, detector, controls.CHANGES)
    elif stage == "identity":
        chosen = [p for c in cameras(split) for p in
                  json.loads((cfg.WORK / "identity" / c / "chosen.json").read_text())]
        rows = composite.run_placements(chosen, detector, controls.make_identity)
    else:
        work = {"synthetic": composite.synthesise, "placebo": controls.make_placebo,
                "reencoded": controls.make_reencoded}[stage]
        plan = json.loads((PLANS / f"{split}.json").read_text())[stage]
        rows = composite.run_placements(
            plan, detector, work, changes=controls.CHANGES if stage == "synthetic" else None)
    trials.save(rows, split, stage)


def held_out_run() -> None:
    """The single scoring run on held-out cameras, then the report."""
    from . import detect, page

    plan = PLANS / "held_out.json"
    if not plan.exists():
        raise SystemExit("run the plan stage for held_out first")
    zones = len(settled("held_out"))
    if zones < cfg.MIN_HELD_OUT_ZONES:
        raise SystemExit(f"only {zones} usable held-out zones; stop and tell the user")
    check_frozen()
    ledger = detect.open_held_out(check_inputs("held_out"))
    tool = detect.Detector(held_out_open=True)
    for stage in SCORED:
        if stage not in ledger["stages"]:
            score("held_out", stage, tool)
            detect.record(ledger, stage)
            print(stage, "done", flush=True)
    detect.record(ledger)
    page.write("held_out")
    print(report.headline(json.loads(report.path_of("held_out").read_text())))


def new_folder(path: Path) -> Path:
    """Creates the folder a rebuild writes to. It must be new, and away from anything published."""
    from . import detect

    path = path.resolve()
    if path.exists():
        raise SystemExit(f"{path} already exists; a rebuild only writes to a new folder")
    if detect.is_published(path):
        raise SystemExit(f"{path} is inside the published data; choose another folder")
    if path.is_relative_to(cfg.ROOT) and not path.is_relative_to(cfg.DATA.resolve()):
        raise SystemExit(f"{path} is inside the repository but not in data/, so git would see it")
    path.mkdir(parents=True)
    return path


def rebuild(into: Path | None = None) -> int:
    """Rebuilds the held-out detections in a new folder, in a process that writes nowhere else."""
    from . import detect

    detect.open_rebuild()
    name = f"rebuilt-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    folder = new_folder(into or cfg.DATA / name)
    print("writing to", folder, flush=True)
    return subprocess.run([sys.executable, "-m", "proofofsight.run", "rebuild"],
                          env=os.environ | {"PROOFOFSIGHT_WORK": str(folder)}, cwd=cfg.ROOT).returncode


def rebuild_here() -> int:
    """Recreates every held-out detection from the clips and compares with the published report."""
    from . import detect, verify

    detect.open_rebuild()
    detect.check_writable(PLANS, "held_out")
    cut_people(cameras("held_out"))
    make_plan("held_out")
    tool = detect.Detector(held_out_open=True)
    for stage in SCORED:
        score("held_out", stage, tool)
    problems = verify.check_numbers("held_out")
    for p in problems[:20]:
        print("differs:", p)
    print("rebuilt report matches" if not problems else f"{len(problems)} numbers differ")
    return int(bool(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+",
                        choices=("donors", "plan", *SCORED, "report", "freeze", "held-out", "rebuild"))
    parser.add_argument("--split", default="development", choices=("development", "held_out"),
                        help="for the donors and plan stages; the others score development only")
    parser.add_argument("--cameras", nargs="+", help="only for the donors stage")
    parser.add_argument("--into", type=Path, help="new folder for a rebuild (default: data/rebuilt-<time>)")
    detector, args = None, parser.parse_args()
    for stage in args.stages:
        began = time.time()
        if stage == "donors":
            cut_people(args.cameras or cameras(args.split))
        elif stage == "plan":
            make_plan(args.split)
        elif stage == "held-out":
            held_out_run()
        elif stage == "freeze":
            check_writable(PLANS, "held_out")  # frozen.json describes the published inputs
            FROZEN.write_text(json.dumps(prepared(), indent=1) + "\n")
            print(FROZEN.read_text())
        elif stage == "rebuild":
            raise SystemExit(rebuild(args.into) if cfg.WORK == cfg.DATA else rebuild_here())
        elif stage == "report":
            from . import page

            print(page.write("development"))
        else:
            if detector is None:
                from .detect import Detector

                detector = Detector()
            score("development", stage, detector)
        print(f"{stage}: {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
