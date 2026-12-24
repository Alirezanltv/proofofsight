"""How likely each verdict is on the held-out cameras, if they behave like the development ones.

Layout: the real held-out zones, their real track counts, and the donor of every planned placement.
Behaviour: average recalls, spreads, score noise and correlations measured on development.
Each scenario names the correlations that simulated experiments show on average, noise included,
because that is what development measured. Both controls are assumed to hold.
Held-out detections are not used, and none exist.

Development's pooled and within-camera correlations do not fit together under its own spread between
cameras: with 0.40 inside cameras, the pooled one cannot reach 0.81. So there are three readings, one
for each of these three measurements being off. The within-camera correlation is also set to 0.45,
which the user asked for. Usage: python -m proofofsight.chances
"""

import functools
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from . import manifest, report, run, stats, trials

FILE = report.RESULTS / "chances.json"
RUNS, RESAMPLES = 1000, 1000
PAIRS = ((0, 1), (0, 2), (1, 2))  # of real, pasted, height
LOGISTIC = np.pi**2 / 3  # variance of the logistic distribution


@functools.cache
def layout() -> tuple:
    """(camera, zone, real tracks, donor of each placement) for every usable held-out zone."""
    plan = json.loads((run.PLANS / "held_out.json").read_text())["synthetic"]
    donors, cameras = defaultdict(list), manifest.load()["cameras"]
    for p in plan:
        donors[f"{p['camera']}/{p['zone']}"].append(p["donor"])
    return tuple((*name.split("/"), cameras[name.split("/")[0]]["zones"][name.split("/")[1]]["tracks"],
                  tuple(donors[name])) for name in sorted(run.settled("held_out")))


def _noise(scores: np.ndarray) -> float:
    """Variance of person scores as a share of the most that their average allows."""
    return float(scores.var(ddof=1) / (scores.mean() * (1 - scores.mean())))


def _donor_share(z) -> float:
    """Share of the variation between placements in one zone that goes with the donor."""
    groups = [z.synthetic[z.donors == d] for d in sorted(set(z.donors))]
    n, k = len(z.synthetic), len(groups)
    between = sum(len(g) * (g.mean() - z.synthetic.mean()) ** 2 for g in groups) / (k - 1)
    inside = sum(((g - g.mean()) ** 2).sum() for g in groups) / max(1, n - k)
    size = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    return (between - inside) / (between + (size - 1) * inside)


def measured() -> dict:
    """What development showed, on the logit scale for recalls. Sampling noise is taken out of spreads."""
    heights = {(c, z): v["median_height"] for c, info in manifest.load()["cameras"].items()
               if info["split"] == "development" for z, v in info["zones"].items() if v["usable"]}
    zones = report.build_zones(trials.load("development", "real"), trials.load("development", "synthetic"), heights)
    cameras = np.array([z.camera for z in zones])
    out, means = {}, {}
    for name in ("real", "synthetic"):
        scores = [getattr(z, name) for z in zones]
        mean, n = np.array([s.mean() for s in scores]), np.array([len(s) for s in scores])
        middle = [s for s in scores if 0.05 < s.mean() < 0.95]
        noise = float(np.mean([_noise(s) for s in middle]))
        logit = np.log((mean * n + 0.5) / (n - mean * n + 0.5))
        sampling = np.mean(noise / (n * np.clip(mean * (1 - mean), 0.03, None)))
        inside = np.concatenate([logit[cameras == c] - logit[cameras == c].mean() for c in np.unique(cameras)])
        inner = (inside**2).sum() / (len(zones) - len(np.unique(cameras))) - sampling
        outer = max(0.0, logit.var(ddof=1) - sampling - inner)
        out[name] = {"recall": float(mean.mean()), "logit": float(logit.mean()), "noise": noise,
                     "between_sd": float(outer**0.5), "within_sd": float(inner**0.5)}
        means[name] = mean
    trio = [means["real"], means["synthetic"], np.array([z.height for z in zones])]
    out["pooled"] = [float(stats.spearman(trio[a], trio[b])) for a, b in PAIRS]
    out["within"] = [float(stats.within_camera(trio[a], trio[b], cameras)) for a, b in PAIRS]
    share = float(np.mean([_donor_share(z) for z in zones if 0.05 < z.synthetic.mean() < 0.95]))
    return out | {"donor_sd": float((LOGISTIC * share / (1 - share)) ** 0.5)}


def _root(pairs) -> np.ndarray:
    """A matrix that turns independent draws into draws with these correlations (nearest possible)."""
    m = np.eye(3)
    for (a, b), r in zip(PAIRS, pairs):
        m[a, b] = m[b, a] = r
    values, vectors = np.linalg.eigh(m)
    root = vectors * np.clip(values, 0, None) ** 0.5
    return root / np.linalg.norm(root, axis=1, keepdims=True)


def _scores(rng, chance: np.ndarray, noise: float) -> np.ndarray:
    """Scores between 0 and 1 with these averages and the measured variance."""
    chance, size = np.clip(chance, 1e-6, 1 - 1e-6), 1 / noise - 1
    return rng.beta(chance * size, (1 - chance) * size)


def draw(rng, d: dict, between, within) -> list[stats.Zone]:
    """One simulated held-out study."""
    plan, outer, inner = layout(), _root(between), _root(within)
    shift = {c: outer @ rng.normal(size=3) for c in dict.fromkeys(p[0] for p in plan)}
    effect = {who: rng.normal() * d["donor_sd"] for p in plan for who in dict.fromkeys(p[3])}
    zones, both = [], (d["real"], d["synthetic"])
    share = np.mean([v["between_sd"] ** 2 / (v["between_sd"] ** 2 + v["within_sd"] ** 2) for v in both])
    for camera, name, tracks, donors in plan:
        own = inner @ rng.normal(size=3)
        real, pasted = (v["logit"] + v["between_sd"] * shift[camera][i] + v["within_sd"] * own[i]
                        for i, v in enumerate(both))
        height = share**0.5 * shift[camera][2] + (1 - share) ** 0.5 * own[2]
        luck = np.array([effect[who] for who in donors])
        zones.append(stats.Zone(camera, name, float(height),
                                _scores(rng, np.full(tracks, 1 / (1 + np.exp(-real))), d["real"]["noise"]),
                                _scores(rng, 1 / (1 + np.exp(-pasted - luck)), d["synthetic"]["noise"]),
                                np.array(donors)))
    return zones


def _seen(job) -> tuple:
    """The six correlations one simulated study shows."""
    seed, d, between, within = job
    zones = draw(np.random.default_rng([cfg.SEED, 7, seed]), d, between, within)
    cameras = np.array([z.camera for z in zones])
    trio = [np.array([z.real.mean() for z in zones]), np.array([z.synthetic.mean() for z in zones]),
            np.array([z.height for z in zones])]
    return ([float(stats.spearman(trio[a], trio[b])) for a, b in PAIRS],
            [float(stats.within_camera(trio[a], trio[b], cameras)) for a, b in PAIRS])


def _with_share(d: dict, share: float) -> dict:
    """The same total spreads, with this share of the variance between cameras."""
    out = dict(d)
    for name in ("real", "synthetic"):
        total = (d[name]["between_sd"] ** 2 + d[name]["within_sd"] ** 2) ** 0.5
        out[name] = d[name] | {"between_sd": total * share**0.5, "within_sd": total * (1 - share) ** 0.5}
    return out


def fit(pool, d: dict, pooled, within, reading: str) -> tuple:
    """Hidden values for which simulated studies show the wanted correlations on average."""
    outer, inner, share, base = np.array(pooled, float), np.array(within, float), 0.5, d
    for _ in range(40):
        got = np.array(list(pool.map(_seen, [(i, d, outer, inner) for i in range(400)], chunksize=20))).mean(0)
        off, inside = np.array(pooled) - got[0], np.array(within) - got[1]
        outer, inner = outer + 1.5 * off, inner + inside
        if reading == "spread":  # both correlations hold, so cameras must differ more than measured
            share = float(np.clip(share + off[0], 0.05, 0.95))
            d, outer[0] = _with_share(base, share), 1.0
        elif reading == "within":  # the within-camera one is free: the hidden value is the same at both levels
            inner[0] = outer[0]
        outer, inner = np.clip(outer, -1, 1), np.clip(inner, -1, 1)
    return d, outer, inner


def _study(job) -> dict:
    seed, d, between, within = job
    zones = draw(np.random.default_rng([cfg.SEED, 8, seed]), d, between, within)
    found = stats.correlations(zones, RESAMPLES, seed)
    word, rules = stats.verdict(found, 0.0, 1.0)
    return {"verdict": word, "rules": [bool(v) for v in rules.values()][:3],
            "seen": [found["pooled"], found["within"], found["height"]]}


READINGS = {
    "pooled": "spread as measured, pooled follows",
    "within": "pooled and spread as measured, within-camera follows",
    "spread": "pooled as measured, cameras differ more than measured",
}
ASKED = 0.45
VERDICTS = ("PASS", "NO STATIC ADVANTAGE", "FAIL", "INCONCLUSIVE")


def main() -> None:
    d, table = measured(), []
    per_camera = Counter(p[0] for p in layout())
    big = {c: n for c, n in per_camera.items() if n >= 5}
    print(json.dumps(d), "\n", len(layout()), "zones", dict(per_camera), flush=True)
    with ProcessPoolExecutor(12) as pool:
        cases = [(r, inside, more) for r in READINGS for inside in (d["within"][0], ASKED)
                 if not (r == "within" and inside == ASKED)  # there the within-camera one is free
                 for more in (0, -0.15, 0.15)]  # height alone as good as measured, worse, better
        for reading, inside, more in cases:
            words = READINGS[reading]
            pooled = [d["pooled"][0], *(v + more for v in d["pooled"][1:])]
            within = [inside, *(v + more for v in d["within"][1:])]
            hidden = fit(pool, d, pooled, within, reading)
            got = list(pool.map(_study, [(i, *hidden) for i in range(RUNS)], chunksize=10))
            count, seen = Counter(g["verdict"] for g in got), np.array([g["seen"] for g in got])
            table.append({
                "reading": words, "within_set_to": None if reading == "within" else round(inside, 3),
                "height_shift": more,
                "shown_on_average": dict(zip(("pooled", "within", "height"), seen.mean(0).round(3).tolist())),
                "chance": {v: count[v] / RUNS for v in VERDICTS},
                "rules_1_to_3_met": np.mean([g["rules"] for g in got], 0).round(3).tolist(),
            })
            print(json.dumps(table[-1]), flush=True)
    FILE.write_text(json.dumps({
        "zones": len(layout()), "zones_per_camera": dict(per_camera), "zones_that_count_for_rule_2": sum(big.values()),
        "cameras_that_count_for_rule_2": len(big), "runs": RUNS, "measured": report.rounded(d, 4),
        "scenarios": table}, indent=1) + "\n")


if __name__ == "__main__":
    main()
