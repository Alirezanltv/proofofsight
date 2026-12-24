"""Fixed choices from SPEC.md. Changing any of these changes the experiment."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Where cutouts, plans and detections go. A rebuild sets this to a new folder; inputs stay in DATA.
WORK = Path(os.environ.get("PROOFOFSIGHT_WORK") or DATA)
MANIFEST = ROOT / "manifest.json"

BUCKET = "https://mevadata-public-01.s3.amazonaws.com/"
PREFIX = "drops-123-r13/"
LABEL_COMMIT = "421841a75577b697c314e952e585aecbb1b99e17"
LABEL_API = (
    "https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo/repository/"
    f"archive.tar.gz?sha={LABEL_COMMIT}&path=annotation/DIVA-phase-2/MEVA/"
)
LABEL_SETS = ("kitware", "kitware-meva-training")
DATES = tuple(f"2018-03-{d}" for d in ("05", "07", "09", "11", "12", "13", "15"))

# G505 and G506 were in reserve. They joined when fewer than 60 held-out zones were usable (SPEC.md).
HELD_OUT = ("G299", "G330", "G336", "G341", "G436", "G421", "G331", "G638", "G505", "G506")
DEVELOPMENT = ("G419", "G420", "G423", "G424", "G340", "G328")
SPLIT = {
    **{c: "held_out" for c in HELD_OUT},
    **{c: "development" for c in DEVELOPMENT},
}
SCORED_CLIPS = {"held_out": 4, "development": 6}
DONOR_CLIPS = 2

# Days on which a camera that moved between days kept one viewpoint.
VIEWPOINT_DAYS = {
    "G331": (11, 12, 13, 15),
    "G340": (11, 12, 13, 15),
    "G336": (7, 9, 11, 12, 13, 15),
    "G341": (7, 9, 11, 12, 13, 15),
    "G436": (7, 9, 11, 12, 13, 15),
    "G638": (11, 13, 15),
}

WIDTH = 1920
HEIGHT_1072 = {"G421", "G423", "G638", "G420", "G506", "G328", "G419", "G505"}
GRID = (6, 4)
EDGE = 3  # a box this close to the frame edge is treated as cut off

MIN_TRACKS = 20
MIN_DONORS = 5
MIN_HELD_OUT_ZONES = 45  # below this the held-out run does not start
MAX_KEYFRAMES = 5
IOU_HIT = 0.5

DUPLICATE_IOU = 0.8
LINK_GAP = 30  # frames, one second
LINK_IOU = 0.5
LINK_HEIGHT = (0.8, 1.25)

DOWNLOAD_CAP = 29_000_000_000  # was 20 GB; raised by the user for the larger layout (larger.py)
SEED = 20261223


def frame_height(camera: str) -> int:
    return 1072 if camera in HEIGHT_1072 else 1080
