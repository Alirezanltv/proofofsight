"""Writes REPORT.md, its picture and EXPLORATORY.md from the computed numbers. No number is typed by hand."""

import json

import cv2
import numpy as np

from . import config as cfg
from . import report, stats
from .footage import BACKGROUND
from .trials import clips_of

COLUMNS, ROWS = cfg.GRID
REPORT = cfg.ROOT / "REPORT.md"
EXPLORATORY = cfg.ROOT / "EXPLORATORY.md"  # everything worked out after the result was known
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


LOW = 0.1  # starting recall below which a zone can hardly lose anything


def _unseen(x, y, degree: int) -> float:
    """Share of the variation in y that a curve through x explains, on zones left out one at a time."""
    keep = ~np.eye(len(y), dtype=bool)
    guess = np.array([np.polyval(np.polyfit(x[k], y[k], degree), v) for k, v in zip(keep, x)])
    return float(1 - ((y - guess) ** 2).sum() / ((y - [y[k].mean() for k in keep]) ** 2).sum())


def drop_agreement(n: dict) -> dict:
    """How well real and pasted recall drops agree across zones. Exploratory, from published figures.

    Without the zones that start near zero, it also compares pasted people with simpler predictors of
    the real loss, in points and relative to the starting recall. `ahead` holds the interval of pasted
    people's lead over each: the difference in strength of the two rank correlations.
    """
    zones = n["zones"]
    cameras = np.array([z["camera"] for z in zones])
    start = np.array([[z["real_recall"], z["synthetic_recall"]] for z in zones])
    high, rank = (start >= LOW).all(1), stats.spearman
    rivals = {"start_real": start[high, 0], "start_pasted": start[high, 1],
              "height": np.array([z["height"] for z in zones])[high]}
    draw = lambda c: stats._pick_zones(c, stats.RESAMPLES, np.random.default_rng(cfg.SEED))
    picks, picks_high, out = draw(cameras), draw(cameras[high]), {}
    for name in CHANGED:
        drops = np.array([n["secondary"][name]["per_zone"][f"{z['camera']}/{z['zone']}"] for z in zones])
        out[name] = {"ci": stats.interval(rank(*drops[picks].transpose(2, 0, 1)))}
        for kind, loss in (("points", drops[high]), ("relative", drops[high] / start[high])):
            real, pasted = loss.T
            strength = lambda x: abs(rank(x[picks_high], real[picks_high]))
            out[name][kind] = {
                "pasted": float(rank(pasted, real)),
                **{k: float(rank(v, real)) for k, v in rivals.items()},
                "ahead": {k: stats.interval(strength(pasted) - strength(v)) for k, v in rivals.items()}}
        real, pasted = drops[high].T
        out[name]["unseen"] = [_unseen(pasted, real, 1), _unseen(rivals["start_real"], real, 2)]
    return out | {"low": int((~high).sum()), "left": int(high.sum())}


def standing(level: dict, *rivals: str) -> str:
    """Do pasted people predict the real loss better or worse than these, or is it not clear?

    Better: ahead of each of them on both kinds of loss, all intervals above 0. Worse: behind one of
    them on both kinds, intervals below 0.
    """
    leads = {k: [level[kind]["ahead"][k] for kind in ("points", "relative")] for k in rivals}
    if all(low > 0 for pair in leads.values() for low, _ in pair):
        return "better"
    return "worse" if any(all(high < 0 for _, high in pair) for pair in leads.values()) else "alike"


RIVALS = {"starting recall": ("start_real", "start_pasted"), "person height": ("height",)}
LEVELS = {k: word if word.startswith("strong") else f"mild {word}" for k, word in CHANGED.items()}
FIRST = {"better": "pasted people predict the recall that real people lose clearly better than {} does",
         "alike": "{} alone predicts the recall that real people lose about as well as pasted people do",
         "worse": "{} alone predicts the recall that real people lose clearly better than pasted people do"}
THEN = {"better": "pasted people predict it clearly better than {} does", "alike": "{} alone about as well as pasted people",
        "worse": "{} alone predicts it clearly better"}


def _listed(words) -> str:
    words = list(words)
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def findings(e: dict) -> list[str]:
    """One plain sentence for each group of changes with the same outcome, the weakest changes first."""
    groups = {}
    for k, word in LEVELS.items():
        groups.setdefault(tuple(standing(e[k], *r) for r in RIVALS.values()), []).append(word)
    out, (one, two) = [], RIVALS
    for (first, then), words in groups.items():
        said = f"{FIRST[first].format(one)}, and {THEN[then].format(two)}"
        if first == then == "better":
            said = FIRST[first].format(f"either {one} or {two}")
        out.append(f"For {_listed(words)}, {said}.")
    return out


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
    found = " ".join(findings(drop_agreement(n)))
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

## Exploratory, calculated after the result

{found[:-1]} ([details](EXPLORATORY.md)).

## Limits

- One detector (RT-DETRv2 R18), public daytime footage, {cameras} cameras at one site. This says nothing about live performance or other detectors.
- Labels cover only people in labelled activities, and count tracks, not individuals. The same actors return.
- Pasted people stand at empty spots and moments; real people also bend, sit, stand in groups and hide behind each other. Counting only people who were alone, unhidden and upright on both sides leaves a gap of {(a["pasted_simple"] - a["real_simple"]) * 100:.0f} points instead of {(a["pasted"] - a["real"]) * 100:.0f} (the {a["zones"]} zones where this can be compared). **The gap is unexplained.** Correcting the size of pasted people did not reduce it: on the {same} development zones usable both times it was {before:.1f} points before and is {after:.1f} now.
- Several cameras film the same place at the same time, so some real people count in two or more cameras, and some donors are the same person filmed twice. The intervals in the table treat them all as separate, so they may be too narrow. "Nobody counted twice" above shows what is left without that.

Footage and labels: Multiview Extended Video with Activities (MEVA), mevadata.org, licensed CC-BY-4.0. Rebuild from the clips with `uv run python -m proofofsight.run rebuild`.
"""


def exploratory(n: dict) -> str:
    """EXPLORATORY.md. None of it was planned, and none of it can change the verdict."""
    e, s = drop_agreement(n), n["secondary"]
    row = lambda *cells: "| " + " | ".join(cells) + " |"
    agree = "\n".join(row(word.capitalize(), f"{s[k]['real_drop'] * 100:.1f}", f"{s[k]['synthetic_drop'] * 100:.1f}",
                          f"{s[k]['drop_correlation']:.2f} ({_ci(e[k]['ci'])})", f"{e[k]['points']['pasted']:.2f}")
                      for k, word in LEVELS.items())
    predict = {kind: "\n".join(row(word.capitalize(), *(f"{e[k][kind][x]:.2f}" for x in ("pasted", "start_real", "start_pasted", "height")))
                               for k, word in LEVELS.items()) for kind in ("points", "relative")}
    lead = "\n".join(row(word.capitalize(), *(f"{_ci(e[k]['points']['ahead'][x])}; {_ci(e[k]['relative']['ahead'][x])}"
                                              for x in ("start_real", "start_pasted", "height"))) for k, word in LEVELS.items())
    curve = "; ".join(f"{word} {round(e[k]['unseen'][0] * 100)}% against {round(e[k]['unseen'][1] * 100)}%" for k, word in LEVELS.items())
    steady = all(abs(e[k]["points"]["pasted"] - s[k]["drop_correlation"]) <= 0.1 for k in CHANGED)
    head = "| Change | Pasted people | Starting recall, real | Starting recall, pasted | Person height |\n|---|---|---|---|---|"
    return f"""# Exploratory: do blur and darkening hurt real and pasted people in the same zones?

**Calculated after the result was known.** None of this was preregistered as a test, and it does not count towards the verdict, which stays {n["verdict"]}. See [REPORT.md](REPORT.md) for the result.

{chr(10).join(f"- {x}" for x in findings(e))}

The drops and their correlations came with the one scoring run. Everything else here was worked out afterwards from the published figures in [results/{n["split"]}.json](results/{n["split"]}.json); nothing was scored again.

## Do the drops agree?

Points of recall lost, averaged over {len(n["zones"])} zones. Agreement is the rank correlation of the two drops across zones, with a 95% interval.

| Change | Lost, real | Lost, pasted | Agreement | Agreement without low zones |
|---|---|---|---|---|
{agree}

**Caution:** zones that start near zero cannot lose much, whatever happens to the picture. That alone can make real and pasted drops look alike. The last column leaves out the {e["low"]} zones where real or pasted recall starts below {LOW:.0%}.{" The agreement hardly changes, so near-zero zones do not explain it." if steady else ""}

## Is something simpler just as good?

Rank correlation of each predictor with the real loss, on the other {e["left"]} zones. For pasted people the predictor is their own loss. A minus sign means that zones with more of it lose less; it predicts just as well as a plus.

**Points of recall lost**

{head}
{predict["points"]}

**Relative loss** (points lost divided by starting recall)

{head}
{predict["relative"]}

**Lead of pasted people:** 95% interval of the difference in strength, for points lost; for relative loss. Above 0, pasted people are ahead.

| Change | Over starting recall, real | Over starting recall, pasted | Over person height |
|---|---|---|---|
{lead}

- "Clearly better" means that all intervals of the lead are above 0, on both kinds of loss. "Clearly worse" means both are below 0. For anything else this page says "about as well".
- Zones in the middle could lose the most, which a rank correlation would miss. So a curve was fitted too, and tested on zones it had not seen. Share of the variation in points lost that is explained, pasted people's loss against a curve through real starting recall (below 0% is worse than guessing the average): {curve}.

## Limits

- All intervals redraw zones only, not people, so they are probably too narrow.
- Several comparisons were made on the same zones after seeing the result. Treat them as ideas to test on new cameras, not as findings.
- Mild blur is a Gaussian of 2 px and strong blur of 8 px. Mild darkening is brightness x 0.35 and strong darkening x 0.06. REPORT.md calls the mild ones just blur and darkening. They are applied to the whole picture; real bad weather or night footage was not tested.
"""


def write(split: str) -> str:
    numbers = report.write(split)
    camera = heatmaps(numbers, report.RESULTS / f"heatmaps_{split}.png")
    text = render(numbers, camera)
    if split == "held_out":
        REPORT.write_text(text)
        EXPLORATORY.write_text(exploratory(numbers))
    return text


def expected() -> str:
    """The report text that the published held-out numbers imply."""
    numbers = json.loads(report.path_of("held_out").read_text())
    names = [z["camera"] for z in numbers["zones"]]
    return render(numbers, min(sorted(set(names)), key=lambda c: -names.count(c)))


def expected_exploratory() -> str:
    return exploratory(json.loads(report.path_of("held_out").read_text()))
