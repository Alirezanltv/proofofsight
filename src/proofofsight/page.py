"""Writes REPORT.md and its picture from the computed numbers. No number is typed by hand."""

import json

import cv2
import numpy as np

from . import config as cfg
from . import report
from .footage import BACKGROUND
from .trials import clips_of

COLUMNS, ROWS = cfg.GRID
REPORT = cfg.ROOT / "REPORT.md"
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
MEANING = {
    "PASS": "Zones where the detector misses pasted people are largely the zones where it misses real people, "
            "and pasted people predict this better than person height alone.",
    "NO STATIC ADVANTAGE": "Pasted people do show where real people are missed, but not clearly better than "
                           "simply ranking zones by how tall people appear in them.",
    "FAIL": "Pasted people do not show reliably enough where real people are missed.",
    "INCONCLUSIVE": "This test cannot settle the question either way.",
}


def heatmaps(numbers: dict, path) -> str:
    """Real and synthetic recall side by side on the camera with the most usable zones."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    zones = numbers["zones"]
    names = [z["camera"] for z in zones]
    camera = min(sorted(set(names)), key=lambda c: -names.count(c))
    mine = [z for z in zones if z["camera"] == camera]
    scene = cv2.imread(str(BACKGROUND / f"{clips_of(camera, 'scored')[0]}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = scene.shape
    colours = LinearSegmentedColormap.from_list("blue", RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), layout="constrained", facecolor="white")
    for ax, key, title in zip(axes, ("real_recall", "synthetic_recall"), ("Real people", "Pasted people")):
        ax.imshow(255 - (255 - scene) * 0.45, cmap="gray", vmin=0, vmax=255)
        for z in mine:
            col, row = map(int, z["zone"].split(","))
            x, y, value = col * w / COLUMNS, row * h / ROWS, z[key]
            ax.add_patch(plt.Rectangle((x + 4, y + 4), w / COLUMNS - 8, h / ROWS - 8,
                                       color=colours(value), alpha=0.85, lw=0))
            ax.text(x + w / COLUMNS / 2, y + h / ROWS / 2, f"{value:.0%}", ha="center", va="center",
                    fontsize=13, color="white" if value > 0.4 else "#1a1a1a")
        ax.set_title(f"{title}: share found by the detector", fontsize=12, color="#1a1a1a", loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colours), ax=axes, shrink=0.8, pad=0.01)
    bar.set_ticks([0, 0.5, 1], labels=["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)
    return camera


CHANGED = {"blurred": "blur", "strongly_blurred": "strong blur",
           "darkened": "darkening", "strongly_darkened": "strong darkening"}


def size_fix() -> tuple[int, float, float]:
    """Gap in points before and after pasted sizes were corrected, on the development zones in both."""
    gaps = [{(z["camera"], z["zone"]): z["synthetic_recall"] - z["real_recall"]
             for z in json.loads(report.path_of(name).read_text())["zones"]}
            for name in ("development_before_scale_fix", "development")]
    both = sorted(gaps[0].keys() & gaps[1].keys())
    return len(both), *(float(np.mean([g[z] for z in both]) * 100) for g in gaps)


def _ci(pair) -> str:
    return f"{pair[0]:.2f} to {pair[1]:.2f}"


def render(n: dict, camera: str) -> str:
    m, p, i, h, s, r = n["main"], n["placebo"], n["identity"], n["mostly_hidden"], n["secondary"], n["reencoded"]
    mark = lambda ok: "yes" if ok else "**no**"
    rules = list(n["rules"].values())
    cameras = len({z["camera"] for z in n["zones"]})
    loo = m["leave_one_out"]
    spread = f"{min(loo.values()):.2f} to {max(loo.values()):.2f}" if loo else "not possible with one camera"
    dropped = {k: np.mean(list(v.values())) for k, v in h["share_dropped"].items()}
    where = {"held_out": "held-out", "development": "development"}[n["split"]]
    apart = "".join(f" Without {', '.join(g.split())}, which film the same area: {v:.2f}."
                    for g, v in n["without_shared_views"].items())
    g, calm = n["reassurance"]["average_gap"] * 100, n["reassurance"]["false_reassurance"]
    a = n["gap_check"]
    same, before, after = size_fix()
    lost = ", ".join(n["zones_without_enough_donors"]) or "none"
    t, why = n["shared_moments"], report.fragile_reason(n)
    changes = "; ".join(f"{word} {s[k]['real_drop'] * 100:.0f} / {s[k]['synthetic_drop'] * 100:.0f}, "
                        f"{s[k]['drop_correlation']:.2f}" for k, word in CHANGED.items())
    return f"""# Do pasted people reveal a camera's blind zones?

{f"**This result is fragile.** {why}{chr(10)}{chr(10)}" if why else ""}**Verdict: {n["verdict"]}{", but fragile" if why else ""}.** {MEANING[n["verdict"]]}

Tested on {m["zones"]} zones of {cameras} {where} cameras, scored once under the rules in [PREREGISTRATION.md](PREREGISTRATION.md). "Recall" is the share of labelled people the detector found.

| Rule | Result | Met |
|---|---|---|
| 1. Pooled correlation at least 0.6, 95% interval above 0.3 | {m["pooled"]:.2f} (interval {_ci(m["pooled_ci"])}) | {mark(rules[0])} |
| 2. Correlation inside cameras: interval above 0 | {m["within"]:.2f} ({_ci(m["within_ci"])}) | {mark(rules[1])} |
| 3. Better than person height alone: interval above 0 | {m["pooled"]:.2f} against {m["height"]:.2f}, difference {m["advantage"]:+.2f} ({_ci(m["advantage_ci"])}) | {mark(rules[2])} |
| 4. Placebo patches add at most 2 points of detections | {p["extra"] * 100:+.1f} points ({p["count"]:,} patches) | {mark(rules[3])} |
| 5. Cut-out-and-put-back people agree at least 95% | {i["agreement"]:.1%} ({i["count"]} pastes of {i["units"]} labelled tracks) | {mark(rules[4])} |

![Real and pasted recall on {camera}](results/heatmaps_{n["split"]}.png)

*Camera {camera}, the one with the most usable zones. Zones without a number had too few people to score.*

## Also measured, not part of the verdict

- **Leaving out one camera at a time:** pooled correlation {spread}.{apart}
- **Nobody counted twice** (time slots shared by all cameras on a place, and each pasted person, drawn together): pooled {_ci(t["pooled_ci"])}, inside cameras {_ci(t["within_ci"])}, against height {_ci(t["advantage_ci"])}. The verdict would be {t["verdict"]}{", so it is fragile" if why else ", the same"}. {t["tracks_in_shared_slots"]:,} of {t["tracks"]:,} real tracks come from slots that two or more cameras share; the {t["donors"]} donors were judged by eye to be {t["different_people"]} different people.
- **Re-centred intervals** (the approved ones run low when correlations are high): pooled {_ci(m["centred_ci"]["pooled"])}, inside cameras {_ci(m["centred_ci"]["within"])}, against height {_ci(m["centred_ci"]["advantage"])}.
- **Best correlation the real data allows:** {n["ceiling"]["ceiling"]:.2f}.
- **Without mostly hidden people:** {h["pooled_without"]:.2f} over {h["zones_left"]} zones. On average {dropped["real"]:.0%} of real and {dropped["synthetic"]:.0%} of pasted people per zone were more than half hidden by fixed objects.
- **Gap:** pasted people were found {abs(g):.0f} points {"more" if g >= 0 else "less"} often than real people, averaged over zones.
- **False reassurance** (pasted recall at least 60%, real recall at most 30%): {", ".join(calm) or "no zones"}.
- **Average real recall:** {n["real_recall_iou_0.5"]:.0%}, or {n["real_recall_iou_0.3"]:.0%} with looser box matching (overlap 0.3). Re-encoding alone moved it from {r["original_recall"]:.0%} to {r["reencoded_recall"]:.0%} on {r["people"]} people.
- **Blur and darkening** (points of recall lost by real / pasted people; correlation of the losses across zones): {changes}.
- **Donors per camera:** {", ".join(f"{c} {d}" for c, d in n["donors_per_camera"].items())}. Zones dropped for too few donors: {lost}.

Per-zone figures are in [results/{n["split"]}.json](results/{n["split"]}.json).

## Limits

- One detector (RT-DETRv2 R18), public daytime footage, {cameras} cameras at one site. This says nothing about live performance or other detectors.
- Labels cover only people in labelled activities, and count tracks, not individuals. The same actors return.
- Pasted people stand at empty spots and moments; real people also bend, sit, stand in groups and hide behind each other. Counting only people who were alone, unhidden and upright on both sides leaves a gap of {(a["pasted_simple"] - a["real_simple"]) * 100:.0f} points instead of {(a["pasted"] - a["real"]) * 100:.0f} (the {a["zones"]} zones where this can be compared). **The gap is unexplained.** Correcting the size of pasted people did not reduce it: on the {same} development zones usable both times it was {before:.1f} points before and is {after:.1f} now.
- Several cameras film the same place at the same time, so some real people count in two or more cameras, and some donors are the same person filmed twice. The intervals in the table treat them all as separate, so they may be too narrow. "Nobody counted twice" above shows what is left without that.

Footage and labels: Multiview Extended Video with Activities (MEVA), mevadata.org, licensed CC-BY-4.0. Rebuild from the clips with `uv run python -m proofofsight.run rebuild`.
"""


def write(split: str) -> str:
    numbers = report.write(split)
    camera = heatmaps(numbers, report.RESULTS / f"heatmaps_{split}.png")
    text = render(numbers, camera)
    if split == "held_out":
        REPORT.write_text(text)
    return text


def expected() -> str:
    """The report text that the published held-out numbers imply."""
    numbers = json.loads(report.path_of("held_out").read_text())
    names = [z["camera"] for z in numbers["zones"]]
    return render(numbers, min(sorted(set(names)), key=lambda c: -names.count(c)))
