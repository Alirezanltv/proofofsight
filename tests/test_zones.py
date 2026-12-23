import pytest

from proofofsight.zones import assign, iou, is_cut_off, is_hit, spread, zone_of


def test_iou_known_values():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0


def test_hit_threshold_is_inclusive():
    assert is_hit((0, 0, 10, 10), [(0, 0, 10, 5)])
    assert not is_hit((0, 0, 10, 10), [(0, 0, 10, 4.9)])
    assert not is_hit((0, 0, 10, 10), [])


def test_zone_borders():
    assert zone_of(0, 0, 1080) == (0, 0)
    assert zone_of(319.9, 269.9, 1080) == (0, 0)
    assert zone_of(320, 270, 1080) == (1, 1)
    assert zone_of(1920, 1080, 1080) == (5, 3)
    assert zone_of(100, 269, 1072) == (0, 1)


def test_cut_off_at_sides_and_bottom_only():
    assert is_cut_off((0, 100, 50, 200), 1080)
    assert is_cut_off((1800, 100, 1919, 200), 1080)
    assert is_cut_off((100, 900, 150, 1079), 1080)
    assert not is_cut_off((100, 0, 150, 200), 1080)


def test_track_goes_to_its_main_zone_and_only_scores_there():
    boxes = {t: (100, 100, 140, 200) for t in range(10)}
    boxes |= {t: (500, 100, 540, 200) for t in range(10, 14)}
    zone, keys = assign(boxes, {0, 5, 12}, 1080)
    assert zone == (0, 0)
    assert keys == [0, 5]


def test_track_that_is_always_cut_off_is_unusable():
    assert assign({0: (0, 0, 40, 100)}, {0}, 1080) == (None, [])


def test_spread_keeps_ends_and_limit():
    assert spread([1, 2, 3]) == [1, 2, 3]
    assert spread(list(range(101))) == [0, 25, 50, 75, 100]
