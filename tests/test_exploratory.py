"""The analysis done after the result: honest about simpler explanations, and kept out of the report."""

import json

import numpy as np
import pytest

from proofofsight import page, report, stats


@pytest.fixture(autouse=True)
def fewer_draws(monkeypatch):
    monkeypatch.setattr(stats, "RESAMPLES", 1000)  # the published pages use the full number


def results(zones, drops):
    return {"zones": zones, "secondary": {k: {"per_zone": drops} for k in page.CHANGED}}


def test_zones_that_start_near_zero_are_left_out_of_the_second_agreement():
    """Four low zones lose nothing on either side; in the other six the drops run opposite."""
    zones = [{"camera": "G299", "zone": f"{k},0", "real_recall": v, "synthetic_recall": v, "height": 50 + k}
             for k, v in enumerate([0.02] * 4 + [0.8, 0.7, 0.9, 0.6, 0.75, 0.85])]
    drops = {f"G299/{k},0": [0.0, 0.0] if k < 4 else [k / 20, (13 - k) / 20] for k in range(10)}
    out = page.drop_agreement(results(zones, drops))
    assert out["low"] == 4 and out["blurred"]["points"]["pasted"] == pytest.approx(-1)
    assert stats.spearman(*np.array(list(drops.values())).T) > 0.3  # the low zones alone look like agreement


def world(cause):
    """40 zones whose real loss follows starting recall, height, or something only pasted people feel."""
    rng = np.random.default_rng(5)
    start, height, hidden = rng.uniform(0.3, 1, 40), rng.uniform(30, 200, 40), rng.uniform(0.1, 0.9, 40)
    share = {"start": 1 - start, "height": 30 / height, "hidden": hidden}[cause]
    pasted = hidden if cause != "start" else share  # with "start", pasted people know nothing more
    zones = [{"camera": "G299", "zone": f"{k},0", "real_recall": v, "synthetic_recall": v, "height": h}
             for k, (v, h) in enumerate(zip(start, height))]
    drops = {f"G299/{k},0": [v * a, v * b] for k, (v, a, b) in enumerate(zip(start, share, pasted))}
    return page.drop_agreement(results(zones, drops))["blurred"]


@pytest.mark.parametrize("cause, against_start, against_height", [
    ("hidden", "better", "better"), ("start", "alike", "better"), ("height", "alike", "worse")])
def test_a_simpler_explanation_is_recognised(cause, against_start, against_height):
    level = world(cause)
    assert page.standing(level, "height") == against_height
    assert page.standing(level, "start_real", "start_pasted") == against_start


def test_a_hump_is_found_on_unseen_zones():
    x = np.linspace(0, 1, 30)
    assert page._unseen(x, x * (1 - x), 2) == pytest.approx(1) and page._unseen(x, x * (1 - x), 1) < 0.1


@pytest.fixture
def n():
    return json.loads(report.path_of("held_out").read_text())


def test_the_report_only_has_a_short_summary_with_a_link(n):
    part = page.render(n, "G330").split("## Exploratory, calculated after the result")[1].split("## Limits")[0]
    assert "(EXPLORATORY.md)" in part and "|" not in part and part.strip().count(". ") == 1  # two sentences


def test_the_exploratory_page_says_what_it_is_and_changes_no_number(n):
    before, text = json.dumps(n), page.exploratory(n)
    assert text.split("\n\n")[1].startswith("**Calculated after the result was known.**")
    assert "does not count towards the verdict, which stays INCONCLUSIVE" in text
    assert "zones that start near zero cannot lose much" in text and json.dumps(n) == before
