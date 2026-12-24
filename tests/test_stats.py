import numpy as np
import pytest
from scipy.stats import spearmanr

from proofofsight import stats
from proofofsight.stats import Zone, bootstrap, correlations, spearman, verdict, within_camera


def make_zones(n_cameras=6, per_camera=10, tracks=30, seed=0, link=1.0, height_link=0.0):
    rng = np.random.default_rng(seed)
    zones = []
    for c in range(n_cameras):
        for z in range(per_camera):
            p = rng.uniform(0.1, 0.9)
            q = p if rng.random() < link else rng.uniform(0.1, 0.9)
            h = p if rng.random() < height_link else rng.uniform(0.1, 0.9)
            zones.append(Zone(
                f"C{c}", f"{z},0", h * 100, rng.binomial(1, p, tracks).astype(float),
                rng.binomial(1, q, 30).astype(float), np.arange(30) % 10,
            ))
    return zones


def test_spearman_matches_scipy_including_ties():
    rng = np.random.default_rng(1)
    x, y = rng.integers(0, 5, (4, 20)), rng.integers(0, 5, (4, 20))
    assert spearman(x, y) == pytest.approx([spearmanr(a, b).statistic for a, b in zip(x, y)])


def test_spearman_of_constant_is_zero():
    assert spearman(np.ones(5), np.arange(5)) == 0


def test_within_camera_ignores_differences_between_cameras():
    cameras = np.array(["a"] * 5 + ["b"] * 5)
    real = np.r_[np.arange(5), np.arange(5) + 100]
    synthetic = np.r_[np.arange(5)[::-1], np.arange(5)[::-1] + 100]
    assert spearman(synthetic, real) > 0.4
    assert within_camera(synthetic, real, cameras) == pytest.approx(-1)


def test_within_camera_skips_small_cameras_and_weights_by_size():
    cameras = np.array(["a"] * 5 + ["b"] * 10 + ["c"] * 4)
    x = np.r_[np.arange(5), np.arange(10), np.arange(4)]
    y = np.r_[np.arange(5), -np.arange(10), np.arange(4)]
    assert within_camera(x, y, cameras) == pytest.approx((5 - 10) / 15)


def test_unit_scores_average_frames_before_tracks():
    rows = [{"t": 1, "hit": True}] * 9 + [{"t": 1, "hit": False}] + [{"t": 2, "hit": False}]
    scores = stats.unit_scores(rows, lambda r: r["t"])
    assert scores == {1: 0.9, 2: 0.0}


def test_bootstrap_resamples_whole_tracks():
    """Copying every track's frames must not narrow the interval; more tracks must."""
    wide = stats.interval(bootstrap(make_zones(tracks=20, seed=3), 1500)["pooled"])
    narrow = stats.interval(bootstrap(make_zones(tracks=400, seed=3), 1500)["pooled"])
    assert np.ptp(narrow) < np.ptp(wide)


def test_bootstrap_resamples_donors_not_placements():
    """With all variation between donors, two donors must be far less certain than thirty."""
    rng = np.random.default_rng(0)

    def spread(n_donors):
        good = rng.permutation(np.arange(n_donors) % 2)
        zones = [Zone("A", str(i), 1, np.ones(20), good[np.arange(60) % n_donors].astype(float),
                      np.arange(60) % n_donors) for i in range(6)]
        return np.std(stats._donor_weights(zones, 4000, np.random.default_rng(1))[0])

    assert spread(2) == pytest.approx(0.5 / 2**0.5, rel=0.05)
    assert spread(30) == pytest.approx(0.5 / 30**0.5, rel=0.05)


def test_bootstrap_is_repeatable():
    zones = make_zones()
    assert (bootstrap(zones, 200)["pooled"] == bootstrap(zones, 200)["pooled"]).all()


def test_strong_and_absent_links():
    strong = correlations(make_zones(link=1.0, tracks=60), 1000)
    absent = correlations(make_zones(link=0.0, tracks=60), 1000)
    assert strong["pooled"] > 0.8 and strong["pooled_ci"][0] > 0.6 and strong["advantage_ci"][0] > 0
    assert absent["pooled_ci"][0] < 0 < absent["pooled_ci"][1]


def base(**change):
    good = {"zones": 64, "defined": True, "pooled": 0.7, "pooled_ci": [0.5, 0.8],
            "within_ci": [0.2, 0.7], "advantage_ci": [0.1, 0.5]}
    return good | change


@pytest.mark.parametrize("c, placebo, identity, expected", [
    (base(), 0.02, 0.95, "PASS"),
    (base(zones=29), 0, 1, "INCONCLUSIVE"),
    (base(), 0.021, 1, "INCONCLUSIVE"),
    (base(), 0, 0.949, "INCONCLUSIVE"),
    (base(defined=False), 0, 1, "INCONCLUSIVE"),
    (base(advantage_ci=[-0.1, 0.4]), 0, 1, "NO STATIC ADVANTAGE"),
    (base(within_ci=[-0.1, 0.4]), 0, 1, "INCONCLUSIVE"),
    (base(pooled=0.4, pooled_ci=[0.1, 0.59]), 0, 1, "FAIL"),
    (base(pooled=0.5, pooled_ci=[0.2, 0.6]), 0, 1, "INCONCLUSIVE"),
    (base(pooled=0.4, pooled_ci=[0.1, 0.59]), 0.03, 1, "INCONCLUSIVE"),
    (base(pooled=0.62, pooled_ci=[0.3, 0.8]), 0, 1, "INCONCLUSIVE"),
])
def test_verdicts(c, placebo, identity, expected):
    assert verdict(c, placebo, identity)[0] == expected


def test_zone_variation_test():
    rng = np.random.default_rng(0)
    same = [rng.binomial(1, 0.5, 30).astype(float) for _ in range(20)]
    different = [rng.binomial(1, p, 30).astype(float) for p in np.linspace(0.1, 0.9, 20)]
    assert stats.zone_variation_p(same, 2000) > 0.05
    assert stats.zone_variation_p(different, 2000) < 0.01


def test_ceiling_known_cases():
    sure = [np.full(20, p) for p in np.linspace(0, 1, 15)]
    noise = [np.random.default_rng(i).binomial(1, 0.5, 20).astype(float) for i in range(30)]
    assert stats.ceiling(sure, 200)["ceiling"] == pytest.approx(1)
    assert stats.ceiling(noise, 200)["ceiling"] < 0.6


def test_centred_interval_keeps_its_width_and_moves_onto_the_value():
    draws = np.random.default_rng(0).normal(0.5, 0.1, 20000)
    low, high = stats.interval(draws)
    a, b = stats.centred(draws, 0.7)
    assert (a + b) / 2 == pytest.approx(0.7, abs=0.01) and b - a == pytest.approx(high - low)


def test_gap_and_false_reassurance_zones():
    from proofofsight.report import _reassurance

    def zone(name, real, pasted):
        return Zone("G424", name, 50.0, np.array(real, float), np.array(pasted, float), np.arange(len(pasted)))

    n = _reassurance([zone("2,1", [0, 0, 1, 0, 0], [1, 1, 1, 0]), zone("5,1", [1, 0], [1, 1]),
                      zone("0,0", [0, 0], [1, 0])])
    assert n["false_reassurance"] == ["G424/2,1"]
    assert n["average_gap"] == pytest.approx((0.55 + 0.5 + 0.5) / 3)


def test_gap_check_counts_only_people_alone_unhidden_and_upright(monkeypatch):
    from proofofsight import report

    row = {"clip": "c", "unit": "c#0", "frame": 5, "box": [100, 100, 140, 200]}
    me, near, far = ({"boxes": {5: b}} for b in ((100, 100, 140, 200), (120, 100, 160, 200), (300, 100, 340, 200)))
    monkeypatch.setattr(report, "hidden_share", lambda clip, box, foot_row: 0.0)
    assert report._simple_case(row, [me, far])
    assert not report._simple_case(row, [me, near])
    assert not report._simple_case(row | {"box": [100, 100, 170, 200]}, [me])  # wider than upright
    monkeypatch.setattr(report, "hidden_share", lambda clip, box, foot_row: 0.2)
    assert not report._simple_case(row, [me])
