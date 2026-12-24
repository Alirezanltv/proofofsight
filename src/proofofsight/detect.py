"""The frozen person detector, and the lock that keeps held-out cameras unscored."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config as cfg
from .labels import camera_of

MODEL = "PekingU/rtdetr_v2_r18vd"  # Apache-2.0, trained on COCO
REVISION = "5650961749fa93567c0d46fc7f43ea4f9e914107"
CONFIDENCE = 0.5
SAVE_ABOVE = 0.05  # raw detections below the threshold are kept for inspection only

PREREGISTRATION = cfg.ROOT / "PREREGISTRATION.md"
LEDGER = cfg.ROOT / "HELD_OUT_RUN.json"
RESULTS = cfg.DATA / "raw" / "held_out"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cfg.ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def _hash() -> str:
    return hashlib.sha256(PREREGISTRATION.read_bytes()).hexdigest()


def open_held_out(inputs: str = "") -> dict:
    """Allows the single held-out run, or explains why not. Records it before any scoring.

    A run that was cut short may continue, on exactly the same code and the same prepared
    `inputs` (a hash of the plan and cutouts), with the stages it lacks.
    """
    if not PREREGISTRATION.exists() or not _git("ls-files", PREREGISTRATION.name).strip():
        raise PermissionError("PREREGISTRATION.md is not committed")
    if _git("status", "--porcelain", "--untracked-files=no").strip():
        raise PermissionError("there are uncommitted changes")
    commit = _git("rev-parse", "HEAD").strip()
    if LEDGER.exists():
        ledger = json.loads(LEDGER.read_text())
        if ledger.get("completed"):
            raise PermissionError("held-out cameras were already scored once")
        if ledger["commit"] != commit or ledger["preregistration_sha256"] != _hash():
            raise PermissionError("the code changed since the interrupted held-out run")
        if ledger["inputs_sha256"] != inputs:
            raise PermissionError("the plan or cutouts changed since the interrupted held-out run")
        return ledger
    if _git("log", "--all", "--oneline", "--", LEDGER.name).strip() or any(RESULTS.glob("*")):
        raise PermissionError("held-out results exist but their log is gone; not scoring again")
    ledger = {
        "commit": commit,
        "preregistration_sha256": _hash(),
        "inputs_sha256": inputs,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stages": [],
    }
    LEDGER.write_text(json.dumps(ledger, indent=1) + "\n")
    return ledger


def record(ledger: dict, stage: str | None = None) -> None:
    """Notes a finished stage, or the end of the run when no stage is given."""
    if stage:
        ledger["stages"].append(stage)
    else:
        ledger["completed"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    LEDGER.write_text(json.dumps(ledger, indent=1) + "\n")


def open_rebuild() -> None:
    """Allows scoring again only to reproduce a finished, published run."""
    if not LEDGER.exists() or not json.loads(LEDGER.read_text()).get("completed"):
        raise PermissionError("there is no finished held-out run to reproduce")
    if json.loads(LEDGER.read_text())["preregistration_sha256"] != _hash():
        raise PermissionError("PREREGISTRATION.md changed after scoring")


PUBLISHED = ("donors", "identity", "plans", "raw", "activity", "background", "tracks", "labels", "video")


def is_published(path: Path) -> bool:
    """Is this inside one of the folders that the published result was made from?"""
    path = Path(path).resolve()
    return any(path.is_relative_to((cfg.DATA / name).resolve()) for name in PUBLISHED)


def check_writable(path: Path, split: str) -> None:
    """Refuses to replace held-out cutouts, plans or detections once the result is published."""
    finished = LEDGER.exists() and json.loads(LEDGER.read_text()).get("completed")
    if split == "held_out" and finished and is_published(path):
        raise PermissionError(f"{path} belongs to the published held-out result and is frozen")


def check_allowed(clip: str, held_out_open: bool) -> None:
    split = cfg.SPLIT.get(camera_of(clip))
    if split != "development" and not (held_out_open and split == "held_out"):
        raise PermissionError(f"{clip} belongs to a {split} camera and must not be scored yet")


class Detector:
    def __init__(self, held_out_open: bool = False, batch: int = 16):
        import torch
        from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

        self.torch, self.batch, self.held_out_open = torch, batch, held_out_open
        self.processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION)
        model = RTDetrV2ForObjectDetection.from_pretrained(MODEL, revision=REVISION)
        self.model = model.to("cuda").eval()
        self.person = next(i for i, n in model.config.id2label.items() if n == "person")

    def __call__(self, clip: str, frames: list[np.ndarray]) -> list[list[list[float]]]:
        """Person boxes [x1, y1, x2, y2, score] for each BGR frame of a clip."""
        check_allowed(clip, self.held_out_open)
        torch, out = self.torch, []
        for start in range(0, len(frames), self.batch):
            chunk = [
                torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1).to("cuda")
                for f in frames[start : start + self.batch]
            ]
            inputs = self.processor(images=chunk, return_tensors="pt", device="cuda")
            with torch.inference_mode():
                raw = self.model(**inputs)
            found = self.processor.post_process_object_detection(
                raw, threshold=SAVE_ABOVE, target_sizes=[f.shape[1:] for f in chunk]
            )
            for f in found:
                keep = f["labels"] == self.person
                rows = torch.cat([f["boxes"][keep], f["scores"][keep, None]], 1).cpu().numpy()
                out.append([[round(float(v), 3) for v in r] for r in rows])
        return out


def confident(detections) -> list:
    """The detections that count, at the one threshold fixed in advance."""
    return [d[:4] for d in detections if d[4] >= CONFIDENCE]
