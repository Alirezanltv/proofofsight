"""The stricter check: people known to be shared must never count as independent evidence twice."""

import json

import numpy as np
import pytest

from proofofsight import page, report, stats
from proofofsight.stats import Zone, _pick_zones, _shared_draws


def zone(camera, name, real, moments, place, pasted=None, people=None, height=50.0):
    pasted = np.array([0.0, 1.0] * 5 if pasted is None else pasted, float)
    people = np.array([f"{place}{i}" for i in range(len(pasted))] if people is None else people)
    return Zone(camera, name, height, np.array(real, float), pasted, people,
                place=place, moments=np.array(moments), people=people)


def draws(zones, n=20_000):
    return _shared_draws(zones, n, np.random.default_rng(3))


def test_a_person_filmed_by_two_cameras_counts_once():
    """40 people, all filmed by both cameras: 80 tracks, but only the certainty of 40 people."""
    seen = np.arange(40) % 2
    who = [f"moment {i}" for i in range(40)]
    a, b = zone("A", "0,0", seen, who, "hall"), zone("B", "0,0", seen, who, "hall")
    real, _ = draws([a, b])
    once, twice = 0.5 / 40**0.5, 0.5 / 80**0.5
    assert real[:, 0] == pytest.approx(real[:, 1])
    assert np.std(real.mean(1)) == pytest.approx(once, rel=0.05)
    apart = [z.real[np.random.default_rng(i).integers(0, 40, (20_000, 40))].mean(1) for i, z in enumerate((a, b))]
    assert np.std(np.mean(apart, 0)) == pytest.approx(twice, rel=0.05)


def test_the_same_people_in_different_places_stay_independent():
    seen, who = np.arange(40) % 2, [f"moment {i}" for i in range(40)]
    real, synthetic = draws([zone("A", "0,0", seen, who, "hall"), zone("B", "0,0", seen, who, "yard")])
    assert abs(np.corrcoef(real.T)[0, 1]) < 0.03
    assert abs(np.corrcoef(synthetic.T)[0, 1]) < 0.03


def test_a_pasted_person_used_in_two_cameras_is_drawn_once():
    people = [f"p{i}" for i in range(10)]
    zones = [zone(c, "0,0", [0, 1] * 10, ["m"] * 20, "hall", people=people) for c in "AB"]
    _, synthetic = draws(zones)
    assert synthetic[:, 0] == pytest.approx(synthetic[:, 1])
    # ten donors who are only two people are worth two people
    two = [zone("A", "0,0", [0, 1] * 10, ["m"] * 20, "hall", people=["x", "y"] * 5)]
    seen = draws(two)[1][:, 0]
    assert np.nanstd(seen) == pytest.approx(0.5 / 2**0.5, rel=0.05)


def test_everybody_in_a_drawn_moment_comes_along_and_nobody_else():
    """A zone filmed in one moment is not seen when that moment is not drawn."""
    zones = [zone("A", "0,0", [1] * 6, ["m0"] * 6, "hall"),
             zone("B", "1,0", [0, 0, 1, 1, 0], ["m1", "m1", "m2", "m2", "m1"], "hall")]
    real, _ = draws(zones)
    assert np.isnan(real[:, 0]).mean() == pytest.approx((2 / 3) ** 3, abs=0.01)
    assert np.nanmin(real[:, 0]) == 1
    # recall of B is 2 m2 / (3 m1 + 2 m2), with m1 + m2 between 0 and 3
    possible = {2 * b / (3 * a + 2 * b) for a in range(4) for b in range(4 - a) if a + b}
    assert set(np.unique(real[~np.isnan(real[:, 1]), 1]).round(9)) == {round(v, 9) for v in possible}


def test_spearman_leaves_out_what_was_not_seen():
    x, y = np.array([[3.0, 1, np.nan, 2, 5]]), np.array([[2.0, 1, 9, 4, np.nan]])
    seen = ~(np.isnan(x) | np.isnan(y))
    assert stats._spearman_where(x, y, seen)[0] == pytest.approx(stats.spearman(x[seen], y[seen]))


def crowd(shared: bool, seed=0):
    """Two gym cameras. If shared, each period has its own hit rate for everybody in both."""
    rng, zones = np.random.default_rng(seed), []
    luck = rng.uniform(-0.45, 0.45, 8)
    for camera in ("G299", "G330"):
        for k in range(8):
            when = np.arange(40) % 8
            rate = np.clip(0.1 + 0.1 * k + (luck[when] if shared else 0), 0.02, 0.98)
            zones.append(zone(camera, f"{k % 6},{k // 6}", rng.random(40) < rate, [f"t{w}" for w in when], "gym",
                              rng.random(30) < 0.1 + 0.1 * k, np.arange(30) % 10, 50 + k))
    return zones


def test_shared_moments_widen_the_interval_and_zone_draws_stay_the_same():
    zones = crowd(shared=True)
    usual, strict = stats.bootstrap(zones, 3000), stats.shared_bootstrap(zones, 3000)
    assert np.ptp(stats.interval(strict["pooled"])) > np.ptp(stats.interval(usual["pooled"]))
    cameras = np.array([z.camera for z in zones])
    a, b = (_pick_zones(cameras, 50, np.random.default_rng(7)) for _ in range(2))
    assert (a == b).all()


def test_the_check_is_repeatable():
    zones = crowd(shared=False)
    assert (stats.shared_bootstrap(zones, 200)["within"] == stats.shared_bootstrap(zones, 200)["within"]).all()


def test_time_slots_join_overlapping_clips_of_one_place_only():
    a, b, c, d, e = ("2018-03-07.17-30-00.17-35-00.school.G336", "2018-03-07.17-34-59.17-39-59.bus.G505",
                     "2018-03-07.17-39-59.17-44-59.bus.G506", "2018-03-07.17-30-00.17-35-00.school.G299",
                     "2018-03-08.17-30-00.17-35-00.bus.G505")
    slot = report.moments([e, d, c, b, a])
    assert slot[a] == slot[b]
    assert len({slot[a], slot[c], slot[d], slot[e]}) == 4  # touching, another place, another day


def test_places_hold_every_camera_once_and_known_shared_people_are_real_donors():
    cameras = [c for group in report.PLACES.values() for c in group]
    assert len(cameras) == len(set(cameras))
    people = json.loads(report.SAME_PERSON.read_text())
    donors = [d for p in people for d in p["donors"]]
    assert len(donors) == len(set(donors))
    in_use = {v["donor"] for c in json.loads((report.cfg.ROOT / "donors.json").read_text()).values() for v in c.values()}
    assert set(donors) <= in_use
    for p in people:
        assert len({report.place_of(d.split("#")[0].split(".")[-1]) for d in p["donors"]}) == 1


def test_moments_line_up_with_the_scores():
    rows = [{"kind": "real", "camera": "G299", "zone": "1,1", "unit": f"{c}#{n}", "clip": c, "frame": n,
             "box": [0, 0, 10, 20], "detections": [[0, 0, 10, 20, 0.9]] if c.endswith("30") else []}
            for n in range(3) for c in ("2018-03-07.17-30-00.17-35-00.school.G299".replace("G299", "G330"),
                                        "2018-03-07.17-40-00.17-45-00.school.G299")]
    pasted = [{"kind": "synthetic", "camera": "G299", "zone": "1,1", "unit": f"s{k}", "clip": rows[0]["clip"],
               "frame": 0, "box": [0, 0, 10, 20], "detections": [], "donor": f"d{k}"} for k in range(5)]
    zones = report.build_zones(rows, pasted, {("G299", "1,1"): 50.0}, keep={("G299", "1,1")})
    z = report.with_moments(zones, rows)[0]
    assert [m.endswith("G330") for m in z.moments] == [bool(v) for v in z.real]
    assert z.place == "gym" and list(z.people) == [f"d{k}" for k in range(5)]


def numbers(verdict, strict, **ci):
    main = {"pooled_ci": [0.4, 0.8], "within_ci": [0.1, 0.6], "advantage_ci": [0.05, 0.5]}
    rules = {"1 pooled correlation": True, "2 within cameras": True, "3 beats height": True}
    after = rules | {"2 within cameras": ci.get("within_ci", [1])[0] > 0}
    return {"verdict": verdict, "main": main, "rules": rules,
            "shared_moments": main | ci | {"verdict": strict, "rules": after, "fragile": verdict != strict}}


def test_a_changed_verdict_is_called_fragile_with_the_reason():
    n = numbers("PASS", "INCONCLUSIVE", within_ci=[-0.08, 0.7])
    assert report.headline(n).startswith("PASS, but FRAGILE.")
    assert "0.10 to 0.60 to -0.08 to 0.70, so rule 2 no longer holds" in report.fragile_reason(n)
    assert report.headline(numbers("PASS", "PASS", within_ci=[0.01, 0.7])) == "PASS"


def test_a_fail_that_does_not_survive_names_its_limit():
    n = numbers("FAIL", "INCONCLUSIVE", pooled_ci=[0.1, 0.66], within_ci=[0.1, 0.6])
    n["main"]["pooled_ci"] = [0.1, 0.55]
    assert "from 0.55 to 0.66, and FAIL needs it below 0.6" in report.fragile_reason(n)


def test_the_report_opens_with_a_fragile_result():
    n = json.loads(report.path_of("development").read_text())
    calm = page.render(n, "G423")
    n["shared_moments"] |= {"fragile": True, "verdict": "PASS"}
    n["shared_moments"]["rules"] = dict.fromkeys(n["rules"], True)
    n["rules"] = n["rules"] | {"2 within cameras": False}
    first = page.render(n, "G423").split("\n\n")
    assert first[1].startswith("**This result is fragile.** The verdict INCONCLUSIVE becomes PASS when")
    assert "rule 2 now holds" in first[1] and first[2].startswith("**Verdict: INCONCLUSIVE, but fragile.**")
    assert calm.split("\n\n")[1].startswith("**Verdict: INCONCLUSIVE.**") and "This result is fragile" not in calm
