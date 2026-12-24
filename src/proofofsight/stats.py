"""Zone recall, correlations, intervals and the verdict. Works only on saved scores."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from . import config as cfg

RESAMPLES = 10_000


@dataclass
class Zone:
    """One usable zone. Scores are per track or per placement, already averaged over frames."""

    camera: str
    zone: str
    height: float
    real: np.ndarray  # one score per real track
    synthetic: np.ndarray  # one score per placement
    donors: np.ndarray  # donor id of each placement
    # Only for the stricter check, which counts nobody twice:
    place: str | None = None  # cameras that film the same place share this name
    moments: np.ndarray | None = None  # time slot of each real track, shared by the cameras of a place
    people: np.ndarray | None = None  # person behind each placement, the same for all their donors


def unit_scores(rows, key) -> dict:
    """Averages hits over the frames of each unit (track or placement): {key: score}."""
    hits: dict = {}
    for row in rows:
        hits.setdefault(key(row), []).append(row["hit"])
    return {k: float(np.mean(v)) for k, v in hits.items()}


def spearman(x, y) -> np.ndarray:
    """Spearman correlation over the last axis; 0 where either side is constant."""
    a, b = rankdata(x, axis=-1), rankdata(y, axis=-1)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    scale = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.divide((a * b).sum(-1), scale, out=np.zeros_like(scale), where=scale > 1e-9)


def within_camera(x, y, cameras: np.ndarray) -> np.ndarray:
    """Per-camera Spearman averaged over cameras with 5+ zones, weighted by zone count."""
    total, weight = 0.0, 0
    for camera in np.unique(cameras):
        here = cameras == camera
        if here.sum() >= 5:
            total = total + here.sum() * spearman(x[..., here], y[..., here])
            weight += here.sum()
    return total / weight if weight else np.full(np.shape(x)[:-1], np.nan)


def _pick_zones(cameras: np.ndarray, n: int, rng) -> np.ndarray:
    picks = np.empty((n, len(cameras)), int)
    for camera in np.unique(cameras):
        index = np.flatnonzero(cameras == camera)
        picks[:, index] = index[rng.integers(0, len(index), (n, len(index)))]
    return picks


def _donor_weights(zones: list[Zone], n: int, rng) -> list[np.ndarray]:
    """Synthetic zone means under donor resampling, one donor draw per camera and resample."""
    out: list = [None] * len(zones)
    for camera in {z.camera: None for z in zones}:
        index = [i for i, z in enumerate(zones) if z.camera == camera]
        donors = sorted({d for i in index for d in zones[i].donors})
        place = {d: k for k, d in enumerate(donors)}
        total = np.zeros((len(index), len(donors)))
        count = np.zeros_like(total)
        for row, i in enumerate(index):
            for donor, score in zip(zones[i].donors, zones[i].synthetic):
                total[row, place[donor]] += score
                count[row, place[donor]] += 1
        p = np.full(len(donors), 1 / len(donors))
        weights = rng.multinomial(len(donors), p, size=n)
        # Redraw the rare resample that leaves some zone without any donor.
        for _ in range(1000):
            empty = (weights @ count.T == 0).any(1)
            if not empty.any():
                break
            weights[empty] = rng.multinomial(len(donors), p, size=int(empty.sum()))
        else:
            raise ValueError(f"{camera}: some zone almost never receives a donor")
        means = (weights @ total.T) / (weights @ count.T)
        for row, i in enumerate(index):
            out[i] = means[:, row]
    return out


def bootstrap(zones: list[Zone], n: int = RESAMPLES, seed: int = cfg.SEED) -> dict:
    """Resamples zones within cameras, whole tracks within zones, and donors within cameras."""
    rng = np.random.default_rng(seed)
    cameras = np.array([z.camera for z in zones])
    picks = _pick_zones(cameras, n, rng)
    synthetic = np.stack(_donor_weights(zones, n, rng), 1)[np.arange(n)[:, None], picks]
    real = np.empty(picks.shape)
    for i, z in enumerate(zones):
        spots = picks == i
        draws = rng.integers(0, len(z.real), (int(spots.sum()), len(z.real)))
        real[spots] = z.real[draws].mean(1)
    height = np.array([z.height for z in zones])[picks]
    pooled = spearman(synthetic, real)
    return {
        "pooled": pooled,
        "within": within_camera(synthetic, real, cameras),
        "advantage": pooled - spearman(height, real),
    }


def _spearman_where(x, y, seen) -> np.ndarray:
    """Spearman over the last axis, using only the entries that were seen."""
    a, b = (rankdata(np.where(seen, v, np.inf), axis=-1) for v in (x, y))  # unseen ones rank last
    count = np.maximum(seen.sum(-1, keepdims=True), 1)
    a, b = ((v - (v * seen).sum(-1, keepdims=True) / count) * seen for v in (a, b))
    scale = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.divide((a * b).sum(-1), scale, out=np.zeros_like(scale), where=scale > 1e-9)


def _shared_draws(zones: list[Zone], n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Real and pasted recall of every zone when each place draws its time slots and people once.

    Everybody in a drawn slot comes along, in all cameras of the place, so somebody filmed by two
    of them is drawn or left out in both. The same goes for a pasted person. NaN: nobody drawn.
    """
    out = np.full((2, n, len(zones)), np.nan)
    for place in dict.fromkeys(z.place for z in zones):
        here = [i for i, z in enumerate(zones) if z.place == place]
        for kind, (scores, units) in enumerate((("real", "moments"), ("synthetic", "people"))):
            names = {u: k for k, u in enumerate(sorted({u for i in here for u in getattr(zones[i], units)}))}
            times = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
            for i in here:
                which = np.array([names[u] for u in getattr(zones[i], units)])
                count = times @ np.bincount(which, minlength=len(names))
                total = times @ np.bincount(which, getattr(zones[i], scores), minlength=len(names))
                np.divide(total, count, out=out[kind, :, i], where=count > 0)
    return out[0], out[1]


def shared_bootstrap(zones: list[Zone], n: int = RESAMPLES, seed: int = cfg.SEED) -> dict:
    """The stricter check. The same zone draws as `bootstrap`, but nobody is independent evidence twice.

    A zone where nobody was drawn is left out of that resample. As in rule 2, a camera counts
    inside cameras only while 5 zones are left.
    """
    cameras = np.array([z.camera for z in zones])
    picks = _pick_zones(cameras, n, np.random.default_rng(seed))
    line = np.arange(n)[:, None]
    real, synthetic = (v[line, picks] for v in _shared_draws(zones, n, np.random.default_rng([seed, 1])))
    height, seen = np.array([z.height for z in zones])[picks], ~(np.isnan(real) | np.isnan(synthetic))
    pooled = _spearman_where(synthetic, real, seen)
    total, weight = np.zeros(n), np.zeros(n)
    for camera in np.unique(cameras):
        here = cameras == camera
        left = seen[:, here].sum(1)
        left = np.where(left >= 5, left, 0)
        total += left * _spearman_where(synthetic[:, here], real[:, here], seen[:, here])
        weight += left
    return {
        "pooled": pooled,
        "within": np.divide(total, weight, out=np.zeros(n), where=weight > 0),
        "advantage": pooled - _spearman_where(height, real, seen),
    }


def interval(values) -> list[float]:
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def centred(draws, value: float) -> list[float]:
    """The same interval moved onto the measured value. Reported only, never used for a rule."""
    return interval(draws - np.median(draws) + value)


def correlations(zones: list[Zone], n: int = RESAMPLES, seed: int = cfg.SEED) -> dict:
    real = np.array([z.real.mean() for z in zones])
    synthetic = np.array([z.synthetic.mean() for z in zones])
    height = np.array([z.height for z in zones])
    cameras = np.array([z.camera for z in zones])
    draws = bootstrap(zones, n, seed)
    pooled, baseline = float(spearman(synthetic, real)), float(spearman(height, real))
    return {
        "zones": len(zones),
        "defined": bool(np.ptp(real) > 0 and np.ptp(synthetic) > 0),
        "pooled": pooled,
        "pooled_ci": interval(draws["pooled"]),
        "within": float(within_camera(synthetic, real, cameras)),
        "within_ci": interval(draws["within"]),
        "height": baseline,
        "advantage": pooled - baseline,
        "advantage_ci": interval(draws["advantage"]),
        "centred_ci": {
            "pooled": centred(draws["pooled"], pooled),
            "within": centred(draws["within"], float(within_camera(synthetic, real, cameras))),
            "advantage": centred(draws["advantage"], pooled - baseline),
        },
        "leave_one_out": {
            c: float(spearman(synthetic[cameras != c], real[cameras != c]))
            for c in np.unique(cameras).tolist() if (cameras != c).sum() > 1
        },
    }


def verdict(c: dict, placebo_extra: float, identity_agreement: float) -> tuple[str, dict]:
    """The decision rule, checked in the order fixed in SPEC.md. Rates are fractions."""
    tiny = 1e-12
    rules = {
        "1 pooled correlation": c["pooled"] >= 0.6 and c["pooled_ci"][0] > 0.3,
        "2 within cameras": c["within_ci"][0] > 0,
        "3 beats height": c["advantage_ci"][0] > 0,
        "4 placebo": placebo_extra <= 0.02 + tiny,
        "5 identity": identity_agreement >= 0.95 - tiny,
    }
    r = list(rules.values())
    controls = r[3] and r[4]
    if c["zones"] < 30 or not controls or not c["defined"]:
        return "INCONCLUSIVE", rules
    if all(r):
        return "PASS", rules
    if r[0] and r[1]:
        return "NO STATIC ADVANTAGE", rules
    if c["pooled_ci"][1] < 0.6:
        return "FAIL", rules
    return "INCONCLUSIVE", rules


def zone_variation_p(real: list[np.ndarray], n: int = 10_000, seed: int = cfg.SEED) -> float:
    """Permutation test: could zone recalls differ this much if zones did not matter?"""
    rng = np.random.default_rng(seed)
    scores = np.concatenate(real)
    sizes = np.array([len(r) for r in real])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]

    def spread(s):
        means = np.add.reduceat(s, starts, axis=-1) / sizes
        return (sizes * (means - scores.mean()) ** 2).sum(-1)

    seen = spread(scores)
    null = np.concatenate([
        spread(rng.permuted(np.tile(scores, (500, 1)), axis=1)) for _ in range(n // 500)
    ])
    return float((1 + (null >= seen - 1e-9).sum()) / (1 + len(null)))


def ceiling(real: list[np.ndarray], n: int = 2000, seed: int = cfg.SEED) -> dict:
    """Highest correlation the real data allows, from split-half reliability."""
    rng = np.random.default_rng(seed)
    a, b = np.empty((n, len(real))), np.empty((n, len(real)))
    for i, scores in enumerate(real):
        mixed = rng.permuted(np.tile(scores, (n, 1)), axis=1)
        half = len(scores) // 2
        a[:, i], b[:, i] = mixed[:, :half].mean(1), mixed[:, half:].mean(1)
    half_r = float(np.mean(spearman(a, b)))
    reliability = max(0.0, 2 * half_r / (1 + half_r)) if half_r > -1 else 0.0
    return {"split_half": half_r, "reliability": reliability, "ceiling": reliability**0.5}
