"""Runs the experiment's stages. Held-out cameras need an approved, committed preregistration."""

import argparse
import time

from . import config as cfg
from . import trials
from .detect import Detector


def cameras(split: str) -> tuple[str, ...]:
    return {"development": cfg.DEVELOPMENT, "held_out": cfg.HELD_OUT}[split]


def real(split: str, detector: Detector) -> None:
    rows = [r for camera in cameras(split) for r in trials.real_rows(camera)]
    trials.save(trials.detect_original(rows, detector), split, "real")


STAGES = {"real": real}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    detector = None
    for stage in parser.parse_args().stages:
        began = time.time()
        detector = detector or Detector()
        STAGES[stage]("development", detector)
        print(f"{stage}: {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
