import numpy as np

from proofofsight import larger


def rows(**zones):
    return [(tuple(map(int, z[1:].split("_"))), 100.0) for z, n in zones.items() for _ in range(n)]


def test_current_scored_clips_stay_and_new_ones_fill_zones_first():
    clips = {"now": rows(z0_0=20), "busy but full": rows(z0_0=90), "new zone": rows(z1_1=20), "less": rows(z1_1=5)}
    chosen = larger.more_scored(["now"], ["busy but full", "less", "new zone"], clips)
    assert chosen[:2] == ["now", "new zone"]
    assert len(chosen) == 4  # no more clips than there are


def test_ties_go_to_the_clip_with_more_tracks():
    clips = {"now": rows(z0_0=20), "a": rows(z0_0=1), "b": rows(z0_0=9)}
    assert larger.more_scored(["now"], ["a", "b"], clips)[1] == "b"


def test_donor_clips_go_where_zones_are_short():
    tall = {"many for a full zone": np.array([[True, False]] * 50), "few for a short zone": np.array([[False, True]] * 10)}
    assert larger.more_donors(np.array([20, 0]), 0.2, tall, 1) == ["few for a short zone"]
