"""Draws docs/linkedin.png: the held-out gym heatmap, large enough to read on a phone.

Every number comes from results/held_out.json. The camera is the one REPORT.md shows, which is the
one with the most usable zones. Usage: python -m proofofsight.share
"""

import json

import cv2

from . import config as cfg
from . import report
from .footage import BACKGROUND
from .page import RAMP
from .trials import clips_of

PICTURE = cfg.ROOT / "docs" / "linkedin.png"
CAMERA = "G330"  # the gym
SIZE = (1080, 1350)  # 4:5, the tallest shape a phone feed shows in full
INK, SOFT = "#16202c", "#4a5563"
COLUMNS, ROWS = cfg.GRID
CUT = 1  # rows left out at the top: ceiling, without one usable zone


def draw(numbers: dict, scene, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    zones = [z for z in numbers["zones"] if z["camera"] == CAMERA]
    if min(int(z["zone"].split(",")[1]) for z in zones) < CUT:
        raise ValueError("the rows left out contain usable zones")
    colours = LinearSegmentedColormap.from_list("blue", RAMP)
    met, total = sum(numbers["rules"].values()), len(numbers["rules"])
    everywhere = len(numbers["zones"])
    cameras = len({z["camera"] for z in numbers["zones"]})
    gap = 100 * sum(z["synthetic_recall"] - z["real_recall"] for z in numbers["zones"]) / everywhere

    fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), facecolor="white")
    write = lambda x, y, text, size, **k: fig.text(
        x / SIZE[0], 1 - y / SIZE[1], text, fontsize=size * 0.72, va="baseline", **{"color": INK, **k})
    write(40, 70, "Do pasted people reveal", 52, weight="bold")
    write(40, 130, "a camera's blind zones?", 52, weight="bold")
    write(40, 184, f"Result: {numbers['verdict'].lower()}. {met} of {total} preset rules held.", 36)

    h, w = scene.shape
    top = CUT * h // ROWS
    wide = SIZE[0] - 80
    tall = wide * (h - top) / w
    for start, key, title in ((270, "real_recall", "Real people found by the detector"),
                              (766, "synthetic_recall", "Pasted people found")):
        write(40, start - 14, title, 36, weight="bold")
        ax = fig.add_axes((40 / SIZE[0], 1 - (start + tall) / SIZE[1], wide / SIZE[0], tall / SIZE[1]))
        ax.imshow(255 - (255 - scene) * 0.5, cmap="gray", vmin=0, vmax=255, aspect="auto")
        for z in zones:
            col, row = map(int, z["zone"].split(","))
            x, y, value = col * w / COLUMNS, row * h / ROWS, z[key]
            ax.add_patch(plt.Rectangle((x + 4, y + 4), w / COLUMNS - 8, h / ROWS - 8,
                                       color=colours(value), alpha=0.88, lw=0))
            ax.text(x + w / COLUMNS / 2, y + h / ROWS / 2, f"{value:.0%}", ha="center", va="center",
                    fontsize=44 * 0.72, weight="bold", color="white" if value > 0.6 else INK)
        ax.set_xlim(0, w)
        ax.set_ylim(h, top)
        ax.axis("off")
    write(40, 1232, f"One gym camera. Over all {everywhere} zones of {cameras} cameras, pasted", 30, color=SOFT)
    write(40, 1268, f"people were found {gap:.0f} points more often than real people.", 30, color=SOFT)
    write(40, 1304, "Zones without a number had too few people.", 30, color=SOFT)
    write(40, 1338, "Footage: MEVA by Kitware and IARPA, CC BY 4.0, edited", 24, color=SOFT)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=100, metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    scene = cv2.imread(str(BACKGROUND / f"{clips_of(CAMERA, 'scored')[0]}.png"), cv2.IMREAD_GRAYSCALE)
    draw(json.loads(report.path_of("held_out").read_text()), scene, PICTURE)
    print("wrote", PICTURE.relative_to(cfg.ROOT))


if __name__ == "__main__":
    main()
