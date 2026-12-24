"""Checks every downloaded clip and saves its background image. Uses no detector."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import config as cfg
from . import manifest, video
from .download import path_for

BACKGROUND = cfg.DATA / "background"
REPORT = cfg.DATA / "footage.json"
STEP = 150


def check(clip: str) -> dict:
    """Decodes the whole clip; returns its facts and stores its median image."""
    with path_for(clip).open("rb") as f:
        settings = video.encoder_settings(f.read(3_000_000))
    source, count, held = cv2.VideoCapture(str(path_for(clip))), 0, []
    while source.grab():
        if count % STEP == 0:
            ok, image = source.retrieve()
            if not ok:
                raise OSError(f"{clip}: cannot decode frame {count}")
            held.append(image)
        count += 1
    stack = np.stack(held)
    background = np.empty(stack.shape[1:], np.uint8)
    for y in range(0, len(background), 120):  # in strips, to keep memory low
        background[y : y + 120] = np.median(stack[:, y : y + 120], axis=0)
    cv2.imwrite(str(BACKGROUND / f"{clip}.png"), background)
    last = max((max(t["boxes"]) for t in manifest.load_tracks(clip)), default=0)
    colour = background.astype(int)
    return {
        "clip": clip,
        "frames": count,
        "last_labelled": last,
        "size": [stack.shape[2], stack.shape[1]],
        "saturation": round(float((colour.max(2) - colour.min(2)).mean()), 1),
        "settings_differ": {
            k: settings.get(k) for k, v in video.SOURCE_SETTINGS.items() if settings.get(k) != v
        },
    }


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Camera movement between two backgrounds in pixels, and how well they then match."""

    def edges(image):
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grey = cv2.GaussianBlur(cv2.resize(grey, (960, 540), interpolation=cv2.INTER_AREA), (0, 0), 1)
        return cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))

    (dx, dy), match = cv2.phaseCorrelate(edges(a), edges(b), cv2.createHanningWindow((960, 540), cv2.CV_32F))
    return round(dx * 2, 1), round(dy * 2, 1), round(match, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["development", "held_out"])
    parser.add_argument("--cameras", nargs="+", help="only these cameras")
    parser.add_argument("--new", action="store_true", help="decode only clips that were not checked before")
    args = parser.parse_args()
    BACKGROUND.mkdir(parents=True, exist_ok=True)
    cameras = {k: v for k, v in manifest.load()["cameras"].items() if (k in args.cameras if args.cameras else v["split"] in args.splits)}
    clips = [c["clip"] for v in cameras.values() for c in v["clips"]]
    old = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    facts = {c: old[c] for c in clips if args.new and c in old and (BACKGROUND / f"{c}.png").exists()}
    with ProcessPoolExecutor(5) as pool:
        facts |= {f["clip"]: f for f in pool.map(check, [c for c in clips if c not in facts])}
    problems = []
    for camera, info in cameras.items():
        names = [c["clip"] for c in info["clips"]]
        first = cv2.imread(str(BACKGROUND / f"{names[0]}.png"))
        for name in names:
            fact = facts[name]
            fact["shift"] = shift(first, cv2.imread(str(BACKGROUND / f"{name}.png")))
            if fact["last_labelled"] >= fact["frames"]:
                problems.append(f"{name}: labels run past the end of the video")
            if fact["size"] != [cfg.WIDTH, cfg.frame_height(camera)]:
                problems.append(f"{name}: size is {fact['size']}")
            if fact["saturation"] < 3:
                problems.append(f"{name}: no colour")
            if fact["settings_differ"]:
                problems.append(f"{name}: encoder settings {fact['settings_differ']}")
            if max(abs(fact["shift"][0]), abs(fact["shift"][1])) > 15 or fact["shift"][2] < 0.1:
                problems.append(f"{name}: viewpoint differs {fact['shift']}")
        print(camera, [(n[5:16], *facts[n]["shift"]) for n in names], flush=True)
    REPORT.write_text(json.dumps(old | facts, indent=1))
    print(f"{len(clips)} clips decoded fully;", problems or "no problems")


if __name__ == "__main__":
    main()
