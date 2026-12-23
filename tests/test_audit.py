import numpy as np

from proofofsight.audit import check, nearby_height, outside


def people(x, rows, height):
    return [(x, y, height) for y in rows]


def test_only_people_who_stood_close_by_count():
    points = np.array(people(500, range(300, 306), 100) + people(900, range(300, 330), 50)
                      + people(500, range(500, 530), 200), float)
    assert nearby_height(points, 500, 302, 100) == (100, 6)


def test_too_few_people_give_no_height():
    points = np.array(people(500, range(300, 304), 100), float)
    assert nearby_height(points, 500, 302, 100) == (None, 4)


def test_range_is_0_8_to_1_25():
    assert [outside(r) for r in (0.79, 0.8, 1, 1.25, 1.26)] == [True, False, False, False, True]


def test_the_worst_scored_frame_counts_and_empty_places_are_not_checkable():
    class Known:
        points = np.array(people(500, range(300, 306), 100), float)

        def at(self, x, y): return 100

    good, tall, elsewhere = (480, 203, 520, 303), (480, 163, 520, 303), (1480, 163, 1520, 303)
    assert check(Known(), [good, tall, elsewhere])["ratio"] == 1.4
    assert check(Known(), [elsewhere] * 3) is None
