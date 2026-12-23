import pytest

from proofofsight.labels import (
    Track, link_consecutive, merge_duplicates, parse_geom, parse_types, person_tracks,
)

QUOTED = "- {'geom': {'g0': '10 20 30 80', 'id0': 9, 'id1': 1, 'keyframe': True, 'ts0': 5}}"
PLAIN = "- { geom: {id1: 1, id0: 9, ts0: 5, ts1: 4.17, g0: 10 20 30 80, keyframe: true } }"


def walker(start, n, x=0.0, speed=0.0, height=100, ids=("a",), every=1):
    boxes = {
        start + i: (x + speed * i, 200, x + speed * i + 40, 200 + height) for i in range(n)
    }
    return Track(boxes, {t for t in boxes if t % every == 0}, ids)


@pytest.mark.parametrize("line", [QUOTED, PLAIN])
def test_both_spellings_give_the_same_box(line):
    track = parse_geom(line, {"1"})["1"]
    assert track.boxes == {5: (10, 20, 30, 80)}
    assert track.keyframes == {5}


def test_interpolated_boxes_are_not_keyframes():
    assert parse_geom(QUOTED.replace("True", "False"), {"1"})["1"].keyframes == set()
    assert parse_geom(PLAIN.replace("true", "false"), {"1"})["1"].keyframes == set()


@pytest.mark.parametrize("line", [
    "- {'types': {'cset3': {'person': 1.0}, 'id1': 38}}",
    "- { types: { id1: 38, cset3: { person: 1.0 } } }",
])
def test_class_is_read_in_either_key_order(line):
    assert parse_types(line) == {"38": "person"}


def test_unreadable_line_is_an_error():
    with pytest.raises(ValueError):
        parse_geom("- { geom: {id1: 1, g0: 10 20 30, ts0: 5} }", {"1"})


def test_non_people_are_dropped():
    tracks, counts = person_tracks(QUOTED, "- {'types': {'cset3': {'vehicle': 1.0}, 'id1': 1}}")
    assert tracks == [] and counts["raw"] == 0


def test_duplicates_merge_and_neighbours_do_not():
    same = [walker(0, 50, ids=("a",)), walker(20, 50, x=2, ids=("b",))]
    assert [sorted(t.ids) for t in merge_duplicates(same)] == [["a", "b"]]
    apart = [walker(0, 50), walker(0, 50, x=25)]
    assert len(merge_duplicates(apart)) == 2


def test_merge_prefers_hand_drawn_boxes():
    a = Track({0: (0, 0, 40, 100)}, set())
    b = Track({0: (1, 0, 41, 100)}, {0})
    assert merge_duplicates([a, b])[0].boxes[0] == (1, 0, 41, 100)


def test_links_a_walker_across_a_short_gap():
    # 3 px per frame, 20-frame gap: the boxes no longer overlap, but the motion explains it.
    parts = [walker(0, 40, speed=3, ids=("a",)), walker(59, 40, x=177, speed=3, ids=("b",))]
    assert len(link_consecutive(parts)) == 1


@pytest.mark.parametrize("second", [
    walker(80, 40),              # gap longer than a second
    walker(45, 40, height=60),   # different height
    walker(45, 40, x=300),       # somewhere else
])
def test_does_not_link_other_people(second):
    assert len(link_consecutive([walker(0, 40), second])) == 2


def test_ambiguous_continuations_stay_separate():
    assert len(link_consecutive([walker(0, 40), walker(45, 40), walker(46, 40, x=3)])) == 3
