from proofofsight import config as cfg
from proofofsight.manifest import choose, in_viewpoint


def test_moved_cameras_keep_one_viewpoint():
    assert not in_viewpoint("2018-03-12.10-00-00.10-05-00.school.G638")
    assert in_viewpoint("2018-03-13.10-00-00.10-05-00.school.G638")
    assert in_viewpoint("2018-03-05.10-00-00.10-05-00.school.G299")


def test_views_that_overlap_are_on_one_side():
    for group in (("G299", "G330"), ("G336", "G341", "G436"), ("G419", "G420"),
                  ("G340", "G424"), ("G505", "G506")):
        assert len({cfg.SPLIT[c] for c in group}) == 1


def test_choice_separates_scored_and_donor_clips():
    clips = {f"c{i}": [((0, 0), 100.0)] * (10 + i) for i in range(6)}
    scored, donor, zones = choose(clips, 3)
    assert not set(scored) & set(donor)
    assert zones["0,0"]["tracks"] >= cfg.MIN_TRACKS


def test_zone_without_tall_enough_donors_is_not_usable():
    clips = {"a": [((0, 0), 200.0)] * 25, "b": [((1, 1), 50.0)] * 9, "c": [((1, 1), 50.0)] * 8}
    _, _, zones = choose(clips, 1)
    assert zones["0,0"]["donors_tall_enough"] == 0 and not zones["0,0"]["usable"]


def test_donor_ties_go_to_the_clip_with_more_people():
    clips = {"s": [((0, 0), 100.0)] * 50, "a_empty": [], "b": [((0, 0), 100.0)] * 12,
             "c": [((0, 0), 100.0)] * 15}
    _, donor, _ = choose(clips, 1)
    assert set(donor) == {"b", "c"}
