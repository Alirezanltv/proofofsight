"""Simulated experiments with a known answer: do the intervals hold, and how likely is each verdict?

Zone and track counts are the real held-out ones. Zone recalls spread as widely as they did on the
development cameras. Run as: python -m proofofsight.simulate
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from . import manifest, stats
from .trials import usable_zones

SPREAD = 2.2  # logit scale; gives quartiles near the development ones (0.12, 0.47, 0.81)
BETWEEN_CAMERAS = 0.3
DONORS = 16  # per camera, as cut from the held-out cameras
DONOR_EFFECT = 1.0
PLACEMENTS = 30


def layout() -> list[tuple[str, int]]:
    cameras = manifest.load()["cameras"]
    return [(c, v["tracks"]) for c in cfg.HELD_OUT for v in usable_zones(c, cameras).values()]


def _rate(latent):
    return 1 / (1 + np.exp(-SPREAD * latent))


def experiment(job) -> dict:
    """One simulated study. `rho` and `height` are correlations between the hidden zone values."""
    seed, rho, height, resamples = job
    rng, plan = np.random.default_rng([cfg.SEED, seed]), layout()
    root = np.linalg.cholesky(np.array([[1, rho, height], [rho, 1, height], [height, height, 1]]) + 1e-9 * np.eye(3))
    names = sorted({c for c, _ in plan})
    shift = {c: BETWEEN_CAMERAS**0.5 * root @ rng.normal(size=3) for c in names}
    donors = {c: rng.normal(size=DONORS) * DONOR_EFFECT for c in names}
    zone = lambda c, n: shift[c][:, None] + (1 - BETWEEN_CAMERAS) ** 0.5 * root @ rng.normal(size=(3, n))
    zones = []
    for i, (camera, tracks) in enumerate(plan):
        real, synthetic, tall = zone(camera, 1)[:, 0]
        some = rng.choice(DONORS, 15, replace=False)
        who = np.resize(some, PLACEMENTS)
        chance = 1 / (1 + np.exp(-(SPREAD * synthetic + donors[camera][who])))
        zones.append(stats.Zone(camera, str(i), float(tall), (rng.random(tracks) < _rate(real)).astype(float),
                                (rng.random(PLACEMENTS) < chance).astype(float), who.astype(str)))
    result = stats.correlations(zones, resamples, seed)
    # The true answer for these cameras: the same correlations with endless zones and no noise.
    many = {c: zone(c, 400 * sum(p[0] == c for p in plan)) for c in names}
    r, s, h = np.concatenate([many[c] for c in names], 1)
    label = np.concatenate([[c] * many[c].shape[1] for c in names])
    truth = {"pooled": stats.spearman(s, r), "within": stats.within_camera(s, r, label)}
    truth["advantage"] = truth["pooled"] - stats.spearman(h, r)
    draws = stats.bootstrap(zones, resamples, seed)
    centred = {k: stats.interval(draws[k] - np.median(draws[k]) + result[k]) for k in truth}
    recentred = result | {f"{k}_ci": centred[k] for k in truth}
    where = lambda ci, x: "below" if ci[1] < x else "above" if ci[0] > x else "covers"
    return {
        "verdict": stats.verdict(result, 0.0, 1.0)[0],
        "verdict_centred": stats.verdict(recentred, 0.0, 1.0)[0],
        "interval": {k: where(result[f"{k}_ci"], truth[k]) for k in truth},
        "centred": {k: where(centred[k], truth[k]) for k in truth},
        "truth": float(truth["pooled"]),
        "bias": {k: float(result[k] - truth[k]) for k in truth},
    }


def main(runs: int = 200, resamples: int = 1000) -> None:
    """For each interval: share containing the truth, lying wholly below it, and wholly above it."""
    with ProcessPoolExecutor(10) as pool:
        for height in (0.5, 0.3, 0.7):
            for rho in (0.5, 0.7, 0.8, 0.9):
                got = list(pool.map(experiment, [(i, rho, height, resamples) for i in range(runs)], chunksize=5))
                print(f"hidden correlation {rho}, height {height}, true pooled Spearman "
                      f"{np.mean([g['truth'] for g in got]):.2f}, mean error {np.mean([g['bias']['pooled'] for g in got]):+.3f}")
                for kind, word in (("interval", "verdict"), ("centred", "verdict_centred")):
                    parts = [f"{k} " + "/".join(f"{np.mean([g[kind][k] == w for g in got]):.2f}"
                                                 for w in ("covers", "below", "above"))
                             for k in ("pooled", "within", "advantage")]
                    share = {k: round(v / runs, 2) for k, v in Counter(g[word] for g in got).most_common()}
                    print(f"   {kind:8}", " | ".join(parts), "|", share, flush=True)


if __name__ == "__main__":
    main()
